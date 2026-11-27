"""OpenAI-compatible HTTP server for the fast Qwen3.5 path (drop-in for llama-server).

    python -m deepinfer.qwen35.server -m MODEL.gguf --meta META_DIR --host 127.0.0.1 --port 8448 \
        --api-key-file KEYFILE --alias nyx-rp-9b --ctx-size 32768

Routes (same shapes as llama-server):
    GET  /health, /v1/health        {"status": "ok"} once the model is loaded (503 before)
    GET  /v1/models, /models        the model alias
    POST /v1/chat/completions       OpenAI chat (stream=true -> SSE), tools via the GGUF template
    POST /v1/completions            OpenAI legacy completion
    POST /completion                llama.cpp native completion (prompt, n_predict, ...)
    GET  /stats                     counters, last-request timings, MTP acceptance

Sampling follows llama.cpp: defaults temperature 0.8, top_k 40, top_p 0.95,
min_p 0.05, chain top_k -> top_p -> min_p -> temperature.  Decoding uses the
model's MTP head for speculative steps (exact: the output distribution is the
target model's).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

SYSTEM_FINGERPRINT = "deepinfer-sm86-qwen35-fast"


class RequestError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error", **extra):
        super().__init__(message)
        self.status, self.message, self.kind, self.extra = status, message, kind, extra

    def body(self) -> dict:
        return {"error": {"code": self.status, "message": self.message, "type": self.kind, **self.extra}}


# ---------------------------------------------------------------------- template / tokenizer
class ChatTemplate:
    """The GGUF's Jinja chat template, rendered like transformers' apply_chat_template."""

    def __init__(self, source: str, enable_thinking: bool = False):
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(message):
            raise RequestError(400, f"chat template: {message}")

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[jinja2.ext.loopcontrols])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(source)
        self.enable_thinking = enable_thinking

    def render(self, messages: list[dict], tools: list | None = None, add_generation_prompt: bool = True,
               enable_thinking: bool | None = None, **extra) -> str:
        """``extra``: further template variables (``reasoning_effort``, ``preserve_thinking``, ...)."""
        think = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        extra = {k: v for k, v in extra.items() if k not in ("messages", "tools", "add_generation_prompt")}
        return self.template.render(**{**extra, "messages": messages, "tools": tools or None,
                                       "add_generation_prompt": add_generation_prompt, "enable_thinking": think,
                                       "bos_token": "", "eos_token": ""})


def check_messages(messages) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise RequestError(400, "'messages' must be a non-empty array")
    out = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise RequestError(400, "every message needs a 'role'")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    raise RequestError(400, "invalid content part")
                kind = part.get("type", "text")
                if kind in ("image_url", "image", "input_image", "input_audio", "audio"):
                    # same error (and status) as llama-server without an mmproj
                    raise RequestError(500, "image input is not supported - hint: if this is unexpected, "
                                            "you may need to provide the mmproj", "server_error")
                if "text" not in part:
                    raise RequestError(400, f"unsupported content part type {kind!r}")
                parts.append({"type": "text", "text": str(part["text"])})
            m = {**m, "content": parts}
        out.append(m)
    return out


THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def split_reasoning(text: str, opened: bool = False) -> tuple[str, str | None]:
    """(content, reasoning).  ``opened``: the prompt already ends inside ``<think>`` (Qwen3.8 thinking mode),
    so everything up to ``</think>`` (all of it, if generation stopped first) is reasoning."""
    if opened:
        k = text.find(THINK_CLOSE)
        if k < 0:
            return "", text.strip() or None
        return text[k + len(THINK_CLOSE):].lstrip(), text[:k].strip() or None
    m = THINK_RE.match(text)
    if not m:
        return text, None
    return text[m.end():], m.group(1).strip()


class ReasoningRouter:
    """Streams text deltas as ``reasoning_content`` while inside ``<think> ... </think>`` and as ``content``
    after it (llama-server's reasoning format); holds back pieces that could be the start of a tag."""

    def __init__(self, opened: bool):
        self.state = "think" if opened else "start"
        self.buf = ""

    @staticmethod
    def _partial(text: str, tag: str) -> int:
        for n in range(min(len(tag) - 1, len(text)), 0, -1):
            if text.endswith(tag[:n]):
                return n
        return 0

    def feed(self, piece: str) -> list[tuple[str, str]]:
        self.buf += piece
        out: list[tuple[str, str]] = []
        while True:
            if self.state == "start":                     # a reply may itself begin with <think>
                head = self.buf.lstrip()
                if head.startswith(THINK_OPEN):
                    self.buf, self.state = head[len(THINK_OPEN):], "think"
                    continue
                if THINK_OPEN.startswith(head):
                    return out
                self.state = "content"
                continue
            if self.state == "think":
                k = self.buf.find(THINK_CLOSE)
                if k >= 0:
                    if k:
                        out.append(("reasoning_content", self.buf[:k]))
                    self.buf, self.state = self.buf[k + len(THINK_CLOSE):], "after"
                    continue
                keep = self._partial(self.buf, THINK_CLOSE)
                if len(self.buf) > keep:
                    out.append(("reasoning_content", self.buf[:len(self.buf) - keep]))
                    self.buf = self.buf[len(self.buf) - keep:]
                return out
            if self.state == "after":                     # the blank line after </think>
                head = self.buf.lstrip()
                if not head:
                    self.buf = ""
                    return out
                self.buf, self.state = head, "content"
                continue
            if self.buf:
                out.append(("content", self.buf))
                self.buf = ""
            return out

    def flush(self) -> list[tuple[str, str]]:
        rest, self.buf = self.buf, ""
        if not rest or self.state == "after":
            return []
        return [("reasoning_content" if self.state == "think" else "content", rest)]


def parse_tool_calls(text: str) -> tuple[str, list]:
    calls = []
    for m in TOOL_RE.finditer(text):
        args = {}
        for p in PARAM_RE.finditer(m.group(2)):
            raw = p.group(2)
            try:
                args[p.group(1).strip()] = json.loads(raw)
            except (ValueError, TypeError):
                args[p.group(1).strip()] = raw
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    if not calls:
        return text, []
    return text[:text.index("<tool_call>")].rstrip(), calls


# ---------------------------------------------------------------------- incremental detokenizer
class TextStream:
    """Accumulates token ids; yields printable text increments; finds stop strings."""

    COMMIT_EVERY = 32

    def __init__(self, tokenizer, stops: list[str]):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.text = ""
        self.sent = 0
        self.stops = [s for s in stops if s]
        self.hit_stop = False
        # byte-level BPE: decoding a suffix that starts after complete characters is exact, so only the
        # tail since the last commit is re-decoded (linear time for long generations)
        self._committed_text = ""
        self._committed_upto = 0

    def add(self, tid: int) -> None:
        self.ids.append(int(tid))
        tail = self.tok.decode(self.ids[self._committed_upto:], skip_special_tokens=False)
        if tail.endswith("�"):          # incomplete UTF-8 sequence: wait for more tokens
            return
        full = self._committed_text + tail
        if len(self.ids) - self._committed_upto >= self.COMMIT_EVERY:
            self._committed_text, self._committed_upto = full, len(self.ids)
        self.text = full
        for s in self.stops:
            k = self.text.find(s)
            if k >= 0:
                self.text = self.text[:k]
                self.hit_stop = True

    def pending(self) -> str:
        """Text that is safe to emit now (holds back a possible stop-string prefix)."""
        hold = 0
        if not self.hit_stop:
            for s in self.stops:
                for n in range(min(len(s) - 1, len(self.text)), 0, -1):
                    if self.text.endswith(s[:n]):
                        hold = max(hold, n)
                        break
        end = len(self.text) - hold
        out = self.text[self.sent:end] if end > self.sent else ""
        self.sent = max(self.sent, end)
        return out

    def final(self) -> str:
        out = self.text[self.sent:]
        self.sent = len(self.text)
        return out


# ---------------------------------------------------------------------- thermal watchdog
class Thermal:
    """Polls the GPU temperature.  At >= stop_c the running generation ends early (finish_reason
    "length") and new requests wait for <= resume_c: the same last-resort protection the host's
    thermal guard gives llama-server, without killing the process."""

    def __init__(self, stop_c: int = 88, resume_c: int = 80, interval: float = 2.0):
        import subprocess

        self.stop_c, self.resume_c, self.interval = stop_c, resume_c, interval
        self.temp: int | None = None
        self.hot = False
        self.trips = 0
        self._subprocess = subprocess
        if stop_c > 0:
            threading.Thread(target=self._run, daemon=True).start()

    def _read(self) -> int | None:
        try:
            out = self._subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=10).stdout.split()
            return int(out[0]) if out else None
        except Exception:
            return None

    def _run(self) -> None:
        while True:
            t = self._read()
            if t is not None:
                self.temp = t
                if not self.hot and t >= self.stop_c:
                    self.hot = True
                    self.trips += 1
                    sys.stderr.write(f"[deepinfer] GPU {t}C >= {self.stop_c}C: pausing generation\n")
                elif self.hot and t <= self.resume_c:
                    self.hot = False
                    sys.stderr.write(f"[deepinfer] GPU {t}C: resuming\n")
            time.sleep(self.interval)

    def wait_ok(self, max_wait: float = 300.0) -> None:
        t0 = time.time()
        while self.hot and time.time() - t0 < max_wait:
            time.sleep(1.0)


THERMAL: Thermal | None = None


# ---------------------------------------------------------------------- server state
class State:
    def __init__(self, args):
        self.args = args
        self.ready = False
        self.lock = threading.Lock()
        self.api_key = ""
        self.alias = args.alias
        self.started = time.time()
        self.requests = 0
        self.tokens_out = 0
        self.last_timings: dict = {}
        self.runtime = None
        self.tokenizer = None
        self.template = None
        self.stop_ids: list[int] = []
        self.prev_ids: list[int] = []          # previous prompt + reply (token ids only, for prefix statistics)

    def load(self) -> None:
        from tokenizers import Tokenizer

        from .fast import FastQwen35

        args = self.args
        rt = FastQwen35(args.model, max_ctx=args.ctx_size, prefill_chunk=args.prefill_chunk)
        rt.capture()
        meta = Path(args.meta) if args.meta else Path(args.model).parent
        self.tokenizer = Tokenizer.from_file(str(meta / "tokenizer.json"))
        source = rt.meta.get("tokenizer.chat_template")
        cfg_file = meta / "tokenizer_config.json"
        if not source and cfg_file.is_file():
            source = json.loads(cfg_file.read_text(encoding="utf-8")).get("chat_template")
        if not source:
            raise RuntimeError("no chat template in the GGUF or tokenizer_config.json")
        self.template = ChatTemplate(source, enable_thinking=args.enable_thinking)
        stops = {int(rt.meta.get("tokenizer.ggml.eos_token_id", 248046))}
        for piece in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.token_to_id(piece)
            if tid is not None:
                stops.add(int(tid))
        self.stop_ids = sorted(stops)
        self.runtime = rt
        self._warm_up()
        self.ready = True
        print(f"[deepinfer] ready: {Path(args.model).name}, ctx {args.ctx_size}, mtp={rt.has_mtp}, "
              f"stop ids {self.stop_ids}", flush=True)

    def _warm_up(self) -> None:
        """First requests otherwise pay cuBLAS / attention-kernel initialisation (~2-3 s)."""
        from .fast import SamplingParams

        t0 = time.time()
        text = self.template.render([{"role": "user", "content": "你好，" * 300}])
        long_ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        for ids in (long_ids, long_ids[-40:]):
            self.runtime.generate(ids, SamplingParams(temperature=0.0, top_k=1), max_new_tokens=4,
                                  stop_ids=self.stop_ids)
        print(f"[deepinfer] warm-up {time.time() - t0:.1f}s", flush=True)

    def stats(self) -> dict:
        rt = self.runtime
        acc = rt.stats_accepted / rt.stats_steps if rt is not None and rt.stats_steps else None
        return {"model": self.alias, "ready": self.ready, "uptime_s": round(time.time() - self.started, 1),
                "requests": self.requests, "tokens_out": self.tokens_out, "mtp_accept_rate": acc,
                "last": self.last_timings, "n_ctx": self.args.ctx_size,
                "gpu_temp": THERMAL.temp if THERMAL else None, "thermal_trips": THERMAL.trips if THERMAL else 0}


STATE: State | None = None


def sampling_from(payload: dict):
    from .fast import SamplingParams

    def num(key, default, cast=float):
        v = payload.get(key)
        if v is None:
            return default
        try:
            return cast(v)
        except (TypeError, ValueError):
            raise RequestError(400, f"'{key}' must be a number") from None

    temperature = num("temperature", 0.8)
    params = SamplingParams(temperature=temperature, top_k=num("top_k", 40, int), top_p=num("top_p", 0.95),
                            min_p=num("min_p", 0.05), seed=num("seed", -1, int))
    if params.top_k <= 0 or params.top_k > 64:
        params.top_k = 64          # device sampler keeps at most 64 candidates
    return params


def max_new_from(payload: dict, default: int = -1) -> int:
    for key in ("max_completion_tokens", "max_tokens", "n_predict"):
        v = payload.get(key)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                raise RequestError(400, f"'{key}' must be an integer") from None
    return default


def stops_from(payload: dict) -> list[str]:
    stop = payload.get("stop")
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, list) and all(isinstance(s, str) for s in stop):
        return stop
    raise RequestError(400, "'stop' must be a string or an array of strings")


# ---------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "deepinfer-sm86"

    def log_message(self, fmt, *args):
        path = urlparse(self.path).path
        if path not in ("/health", "/v1/health"):
            sys.stderr.write("%s %s %s\n" % (self.command, path, args[1] if len(args) > 1 else ""))

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, err: RequestError) -> None:
        self._send_json(err.status, err.body())

    def _auth(self) -> None:
        key = STATE.api_key
        if not key:
            return
        header = self.headers.get("Authorization", "")
        got = header[7:].strip() if header.lower().startswith("bearer ") else self.headers.get("X-Api-Key", "")
        if not secrets.compare_digest(got.encode(), key.encode()):
            raise RequestError(401, "Invalid API Key", "authentication_error")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, ValueError) as exc:
            raise RequestError(400, f"invalid JSON body: {exc}") from None
        if not isinstance(data, dict):
            raise RequestError(400, "JSON body must be an object")
        return data

    # ---- routes
    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in ("/health", "/v1/health"):
                if STATE.ready:
                    self._send_json(200, {"status": "ok"})
                else:
                    self._send_json(503, {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}})
                return
            self._auth()
            if path in ("/v1/models", "/models"):
                self._send_json(200, {"object": "list", "data": [{
                    "id": STATE.alias, "object": "model", "created": int(STATE.started), "owned_by": "deepinfer-sm86",
                    "meta": {"n_ctx_train": 262144, "n_ctx": STATE.args.ctx_size}}]})
            elif path in ("/stats", "/metrics"):
                self._send_json(200, STATE.stats())
            elif path == "/props":
                self._send_json(200, {"default_generation_settings": {"n_ctx": STATE.args.ctx_size},
                                      "total_slots": 1, "model_path": STATE.args.model, "build_info": SYSTEM_FINGERPRINT})
            else:
                raise RequestError(404, f"File Not Found: {path}", "not_found_error")
        except RequestError as err:
            self._error(err)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            self._auth()
            payload = self._body()
            if not STATE.ready:
                raise RequestError(503, "Loading model", "unavailable_error")
            if path in ("/v1/chat/completions", "/chat/completions"):
                self._chat(payload)
            elif path in ("/v1/completions", "/completions"):
                self._completion(payload, native=False)
            elif path == "/completion":
                self._completion(payload, native=True)
            else:
                raise RequestError(404, f"File Not Found: {path}", "not_found_error")
        except RequestError as err:
            self._error(err)
        except BrokenPipeError:
            pass
        except Exception as exc:  # pragma: no cover - keep the server alive
            import traceback

            traceback.print_exc()
            try:
                self._error(RequestError(500, f"internal error: {exc}", "server_error"))
            except Exception:
                pass
            if "CUDA" in str(exc) or "cuda" in type(exc).__module__.lower():
                # a CUDA fault poisons the context: exit so systemd restarts a clean process
                sys.stderr.write("[deepinfer] CUDA error, exiting for a restart\n")
                sys.stderr.flush()
                os._exit(1)

    # ---- generation core
    def _run(self, prompt_ids: list[int], payload: dict, on_text=None):
        rt = STATE.runtime
        n_ctx = STATE.args.ctx_size
        if len(prompt_ids) >= n_ctx - 4:
            raise RequestError(400, f"request ({len(prompt_ids)} tokens) exceeds the available context size "
                                    f"({n_ctx} tokens), try increasing it", "exceed_context_size_error",
                               n_prompt_tokens=len(prompt_ids), n_ctx=n_ctx)
        params = sampling_from(payload)
        max_new = max_new_from(payload)
        if max_new is None or max_new < 0:
            max_new = n_ctx
        max_new = max(0, min(max_new, n_ctx - len(prompt_ids) - 4))
        stream = TextStream(STATE.tokenizer, stops_from(payload))

        def on_token(tid: int):
            if THERMAL is not None and THERMAL.hot:
                return False
            stream.add(tid)
            if on_text is not None:
                piece = stream.pending()
                if piece and on_text(piece) is False:
                    return False
            return False if stream.hit_stop else None

        speculative = not bool(payload.get("disable_speculative", False))
        if max_new == 0:
            from .fast import GenerationStats

            out, st = [], GenerationStats(prompt_tokens=len(prompt_ids), finish_reason="length")
        else:
            with STATE.lock:
                if THERMAL is not None:
                    THERMAL.wait_ok()
                out, st = rt.generate(prompt_ids, params, max_new_tokens=max_new, stop_ids=STATE.stop_ids,
                                      on_token=on_token, speculative=speculative)
        if stream.hit_stop:
            st.finish_reason = "stop"
        elif THERMAL is not None and THERMAL.hot and st.finish_reason == "stop" and not stream.hit_stop:
            st.finish_reason = "length"            # cut short by the thermal watchdog
        tail = stream.final() if on_text is None else stream.final()
        if on_text is not None and tail:
            on_text(tail)
        timings = {"prompt_n": st.prompt_tokens, "prompt_ms": round(st.prefill_s * 1000, 3),
                   "prompt_per_second": round(st.prefill_tps, 3), "predicted_n": st.completion_tokens,
                   "predicted_ms": round(st.decode_s * 1000, 3), "predicted_per_second": round(st.decode_tps, 3),
                   "mtp_accept_rate": round(getattr(rt, "last_accept_rate", 0.0), 3) if speculative else None}
        common = 0
        for a, b in zip(STATE.prev_ids, prompt_ids):
            if a != b:
                break
            common += 1
        STATE.prev_ids = list(prompt_ids) + list(out)
        timings["common_prefix_with_previous"] = common
        STATE.requests += 1
        STATE.tokens_out += st.completion_tokens
        STATE.last_timings = timings
        sys.stderr.write(f"[deepinfer] prompt {st.prompt_tokens} tok {st.prefill_s:.2f}s ({st.prefill_tps:.0f} tok/s), "
                         f"gen {st.completion_tokens} tok {st.decode_s:.2f}s ({st.decode_tps:.1f} tok/s), "
                         f"{st.finish_reason}, mtp {timings.get('mtp_accept_rate')}, "
                         f"prefix shared with previous {common}\n")
        return stream.text, out, st, timings

    def _prompt_from_chat(self, payload: dict) -> tuple[list[int], bool]:
        """Prompt token ids and whether the rendered prompt leaves a ``<think>`` block open."""
        messages = check_messages(payload.get("messages"))
        tools = payload.get("tools") if payload.get("tool_choice") != "none" else None
        kwargs = dict(payload.get("chat_template_kwargs") or {})
        if not isinstance(kwargs, dict):
            raise RequestError(400, "'chat_template_kwargs' must be an object")
        if payload.get("reasoning_effort") is not None and "reasoning_effort" not in kwargs:
            kwargs["reasoning_effort"] = payload["reasoning_effort"]
        think = kwargs.pop("enable_thinking", None)
        text = STATE.template.render(messages, tools=tools, enable_thinking=think, **kwargs)
        opened = text.rstrip().endswith(THINK_OPEN)
        return STATE.tokenizer.encode(text, add_special_tokens=False).ids, opened

    def _chat(self, payload: dict) -> None:
        if int(payload.get("n", 1) or 1) != 1:
            raise RequestError(400, "only n=1 is supported")
        prompt_ids, opened = self._prompt_from_chat(payload)
        cid = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        model = STATE.alias
        has_tools = bool(payload.get("tools")) and payload.get("tool_choice") != "none"
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def sse(obj) -> bool:
                try:
                    self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError):
                    return False

            def chunk(delta, finish=None):
                return {"choices": [{"finish_reason": finish, "index": 0, "delta": delta}], "created": created,
                        "id": cid, "model": model, "system_fingerprint": SYSTEM_FINGERPRINT,
                        "object": "chat.completion.chunk"}

            sse(chunk({"role": "assistant", "content": None}))
            router = ReasoningRouter(opened)

            def send(parts) -> bool:
                ok = True
                for kind, text in parts:
                    ok = sse(chunk({kind: text})) and ok
                return ok

            _, out, st, timings = self._run(prompt_ids, payload, on_text=lambda piece: send(router.feed(piece)))
            send(router.flush())
            final = chunk({}, st.finish_reason)
            final["usage"] = {"completion_tokens": st.completion_tokens, "prompt_tokens": st.prompt_tokens,
                              "total_tokens": st.prompt_tokens + st.completion_tokens}
            final["timings"] = timings
            sse(final)
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        text, out, st, timings = self._run(prompt_ids, payload)
        content, reasoning = split_reasoning(text, opened)
        message: dict = {"role": "assistant", "content": content}
        finish = st.finish_reason
        if has_tools:
            content2, calls = parse_tool_calls(content)
            if calls:
                message = {"role": "assistant", "content": content2 or None, "tool_calls": calls}
                finish = "tool_calls"
        if reasoning:
            message["reasoning_content"] = reasoning
        self._send_json(200, {
            "choices": [{"finish_reason": finish, "index": 0, "message": message}],
            "created": created, "model": model, "system_fingerprint": SYSTEM_FINGERPRINT,
            "object": "chat.completion",
            "usage": {"completion_tokens": st.completion_tokens, "prompt_tokens": st.prompt_tokens,
                      "total_tokens": st.prompt_tokens + st.completion_tokens},
            "id": cid, "timings": timings})

    def _completion(self, payload: dict, native: bool) -> None:
        prompt = payload.get("prompt", "")
        if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
            prompt_ids = [int(t) for t in prompt]
        elif isinstance(prompt, str):
            prompt_ids = STATE.tokenizer.encode(prompt, add_special_tokens=False).ids
        else:
            raise RequestError(400, "'prompt' must be a string or an array of token ids")
        if not prompt_ids:
            raise RequestError(400, "empty prompt")
        if payload.get("stream"):
            raise RequestError(400, "streaming is only implemented for /v1/chat/completions")
        text, out, st, timings = self._run(prompt_ids, payload)
        if native:
            body = {"content": text, "tokens": out if payload.get("return_tokens") else [], "stop": True,
                    "stop_type": "eos" if st.finish_reason == "stop" else "limit", "model": STATE.alias,
                    "tokens_predicted": st.completion_tokens, "tokens_evaluated": st.prompt_tokens,
                    "timings": timings}
        else:
            body = {"choices": [{"finish_reason": st.finish_reason, "index": 0, "text": text, "logprobs": None}],
                    "created": int(time.time()), "model": STATE.alias, "object": "text_completion",
                    "id": "cmpl-" + uuid.uuid4().hex,
                    "usage": {"completion_tokens": st.completion_tokens, "prompt_tokens": st.prompt_tokens,
                              "total_tokens": st.prompt_tokens + st.completion_tokens}, "timings": timings}
        self._send_json(200, body)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="deepinfer-qwen35-server", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--meta", default=None, help="folder with tokenizer.json (default: next to the GGUF)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--api-key", default=os.environ.get("DEEPINFER_API_KEY", ""))
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--alias", default=None)
    ap.add_argument("-c", "--ctx-size", type=int, default=32768)
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--thermal-stop", type=int, default=88, help="end generation at this GPU temperature (0 = off)")
    ap.add_argument("--thermal-resume", type=int, default=80)
    args = ap.parse_args(argv)
    if args.alias is None:
        args.alias = Path(args.model).stem
    global STATE, THERMAL
    STATE = State(args)
    THERMAL = Thermal(args.thermal_stop, args.thermal_resume) if args.thermal_stop > 0 else None
    if args.api_key_file:
        STATE.api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    elif args.api_key:
        STATE.api_key = args.api_key
    family = __import__("socket").AF_INET6 if ":" in args.host else __import__("socket").AF_INET
    _Server.address_family = family
    httpd = _Server((args.host, args.port), Handler)
    print(f"[deepinfer] listening on {args.host}:{args.port} (loading model ...)", flush=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        STATE.load()
    except Exception:
        import traceback

        traceback.print_exc()
        httpd.shutdown()
        return 1
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    httpd.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
