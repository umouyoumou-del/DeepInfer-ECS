"""OpenAI-compatible server for MimiCat V1 (Ling-3.0 base) with built-in web search (SearXNG).

    python -m deepinfer.ling3.server -m MODEL_DIR --host 127.0.0.1 --port 8450 --alias mimicat-v1 \
        --web-search http://127.0.0.1:18888 [--api-key-file KEYFILE] [-c 32768]

Routes: GET /health, /v1/models, /stats; POST /v1/chat/completions (stream=true -> SSE), /v1/completions.

Chat extras:
* ``chat_template_kwargs.enable_thinking`` (default from ``--thinking``): reasoning goes to ``reasoning_content``;
* ``web_search`` (bool, default from ``--web-search-default``): offer the built-in ``web_search`` tool; the
  server runs the searches itself (up to ``--max-tool-rounds``) and streams the reasoning around them.
  Client-defined tools keep the normal OpenAI flow (``finish_reason = "tool_calls"``).
* long context (on unless ``--no-long-context``): a conversation longer than the context (up to
  ``--longctx-capacity`` tokens, 10M by default) is answered from the latest messages plus what the archive
  recalls for the last user message (:mod:`deepinfer.ling3.longctx`); ``conversation_id`` names the archive,
  ``long_context: false`` opts a request out, ``timings.longctx`` reports what was done.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ..qwen35.server import ChatTemplate, RequestError, TextStream

SYSTEM_FINGERPRINT = "mimicat-v1"
WEB_SEARCH_TOOL = {"type": "function", "function": {
    "name": "web_search",
    "description": "Search the web for current or factual information. Returns numbered results "
                   "(title, URL, snippet); cite them as [n].",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "search keywords, in the language most likely to find answers"}},
        "required": ["query"]}}}

# --default-system: the identity sentence of MimiCat's training data (identity_data.SYS_PLAIN[lang][0], the same
# text MimiCode's persona.ts uses) for requests that bring no system prompt of their own
DEFAULT_SYSTEM = {
    "zh": "你是MimiCat，一个中英日三语的对话模型，擅长角色扮演和写作。回答简洁自然。",
    "en": "You are MimiCat, a trilingual (Chinese/English/Japanese) conversational model good at roleplay and "
          "writing. Answer concisely and naturally.",
    "ja": "あなたはMimiCat。中国語・英語・日本語に対応する対話モデルで、ロールプレイと文章作成が得意。自然で簡潔に答える。",
}
TOOL_RE = re.compile(r"<tool_call>\s*([^\n<]+)(.*?)</tool_call>", re.S)    # name: the whole first line
ARG_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


# ---------------------------------------------------------------------- output parsing
def split_reasoning(text: str, thinking: bool) -> tuple[str, str | None]:
    """The prompt ends in ``<think>`` when thinking: everything before the first ``</think>`` is reasoning."""
    if thinking:
        k = text.find("</think>")
        if k < 0:
            return "", text.strip() or None              # cut off while still thinking
        return text[k + len("</think>"):].lstrip("\n"), text[:k].strip() or None
    if text.startswith("<think>") and "</think>" in text:
        k = text.find("</think>")
        return text[k + 8:].lstrip("\n"), text[7:k].strip() or None
    return text, None


def _param_types(tools) -> dict[str, dict[str, str]]:
    out = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        props = ((fn.get("parameters") or {}).get("properties") or {})
        out[fn.get("name", "")] = {k: (v or {}).get("type", "") for k, v in props.items()}
    return out


def parse_tool_calls(text: str, tools=None) -> tuple[str, list[dict]]:
    """Ling tool-call markup -> (content before the first call, [{"name", "arguments": dict}]).

    The template writes string arguments raw and everything else as JSON, so values are JSON-decoded unless
    the tool schema declares the parameter a string."""
    types = _param_types(tools)
    calls = []
    for m in TOOL_RE.finditer(text):
        name = m.group(1).strip()
        args = {}
        for a in ARG_RE.finditer(m.group(2)):
            key, raw = a.group(1).strip(), a.group(2).strip("\n")
            if types.get(name, {}).get(key) == "string":
                args[key] = raw
                continue
            try:
                args[key] = json.loads(raw)
            except (ValueError, TypeError):
                args[key] = raw
        calls.append({"name": name, "arguments": args})
    if not calls:
        return text, []
    return text[: text.index("<tool_call>")].rstrip(), calls


def openai_calls(calls: list[dict]) -> list[dict]:
    return [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
            for c in calls]


def normalise_messages(messages) -> list[dict]:
    """OpenAI chat messages -> what the Ling template expects (string content, dict tool arguments)."""
    if not isinstance(messages, list) or not messages:
        raise RequestError(400, "'messages' must be a non-empty array")
    out = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise RequestError(400, "every message needs a 'role'")
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                kind = p.get("type", "text") if isinstance(p, dict) else "?"
                if kind != "text" or "text" not in p:
                    raise RequestError(400, f"unsupported content part type {kind!r} (text only)")
                parts.append(str(p["text"]))
            m["content"] = "".join(parts)
        elif c is None:
            m["content"] = ""
        if m["role"] == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"input": args}
                tcs.append({"name": fn.get("name", ""), "arguments": args if isinstance(args, dict) else {"input": args}})
            m["tool_calls"] = tcs
        out.append(m)
    return out


class StreamRouter:
    """Route generated text increments into reasoning / content deltas; stop content at ``<tool_call>``."""

    def __init__(self, thinking: bool):
        self.mode = "reasoning" if thinking else "content"
        self.buf = ""
        self.blocked = False

    def feed(self, piece: str) -> list[tuple[str, str]]:
        self.buf += piece
        out = []
        while self.buf:
            if self.mode == "reasoning":
                k = self.buf.find("</think>")
                if k >= 0:
                    if k:
                        out.append(("reasoning", self.buf[:k]))
                    self.buf = self.buf[k + 8:].lstrip("\n")
                    self.mode = "content"
                    continue
                hold = _partial_suffix(self.buf, "</think>")
                emit = self.buf[: len(self.buf) - hold]
                if emit:
                    out.append(("reasoning", emit))
                self.buf = self.buf[len(emit):]
                break
            if self.blocked:
                self.buf = ""
                break
            k = self.buf.find("<tool_call>")
            if k >= 0:
                if self.buf[:k].strip():
                    out.append(("content", self.buf[:k].rstrip()))
                self.blocked = True
                self.buf = ""
                break
            hold = _partial_suffix(self.buf, "<tool_call>")
            emit = self.buf[: len(self.buf) - hold]
            if emit:
                out.append(("content", emit))
            self.buf = self.buf[len(emit):]
            break
        return out


def _partial_suffix(text: str, tag: str) -> int:
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


# ---------------------------------------------------------------------- web search
class WebSearch:
    def __init__(self, base_url: str, n: int = 6, timeout: float = 15.0):
        self.base, self.n, self.timeout = base_url.rstrip("/"), n, timeout

    def __call__(self, query: str, lang: str | None = None) -> str:
        params = {"q": query, "format": "json"}
        if lang:
            params["language"] = lang
        try:
            with urllib.request.urlopen(f"{self.base}/search?{urllib.parse.urlencode(params)}",
                                        timeout=self.timeout) as r:
                data = json.load(r)
        except Exception as e:  # noqa: BLE001
            return f"(search failed: {type(e).__name__})"
        rows = []
        seen = set()
        for x in data.get("results", []):
            url = x.get("url", "")
            if not url or url in seen:
                continue
            seen.add(url)
            snippet = re.sub(r"\s+", " ", x.get("content") or "").strip()[:300]
            rows.append(f"[{len(rows) + 1}] {x.get('title', '').strip()}\n{url}\n{snippet}")
            if len(rows) >= self.n:
                break
        return "\n\n".join(rows) if rows else "(no results)"


def guess_lang(text: str) -> str | None:
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    if re.search(r"[一-鿿]", text):
        return "zh-CN"
    return None


# ---------------------------------------------------------------------- state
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
        self.searches = 0
        self.last_timings: dict = {}
        self.runtime = None
        self.tokenizer = None
        self.template = None
        self.longctx = None
        self.stop_ids: list[int] = []
        self.search = WebSearch(args.web_search) if args.web_search else None

    def load(self, runtime=None) -> None:
        from tokenizers import Tokenizer

        args = self.args
        meta = Path(args.meta or args.model)
        self.tokenizer = Tokenizer.from_file(str(meta / "tokenizer.json"))
        src = meta / "chat_template.jinja"
        source = src.read_text(encoding="utf-8") if src.is_file() else \
            json.loads((meta / "tokenizer_config.json").read_text(encoding="utf-8")).get("chat_template")
        self.template = ChatTemplate(source, enable_thinking=args.thinking)
        self.stop_ids = sorted({t for t in (self.tokenizer.token_to_id("<|role_end|>"),
                                            self.tokenizer.token_to_id("<|endoftext|>")) if t is not None})
        if getattr(args, "long_context", True):
            from .longctx import LongContext
            self.longctx = LongContext(self.tokenizer, n_ctx=args.ctx_size, window=args.longctx_window,
                                       recall=args.longctx_recall, reserve=args.longctx_reserve,
                                       capacity=args.longctx_capacity, root=args.longctx_dir,
                                       log=lambda s: sys.stderr.write(s + "\n"))
        if runtime is None:
            from .runtime import Ling3Runtime
            runtime = Ling3Runtime(args.model, max_ctx=args.ctx_size, expert_budget_gib=args.expert_budget,
                                   prefill_chunk=args.prefill_chunk, adapter=args.adapter)
        self.runtime = runtime
        self.ready = True
        print(f"[deepinfer] ready: {self.alias}, ctx {args.ctx_size}, stop ids {self.stop_ids}, "
              f"web search {'on' if self.search else 'off'}", flush=True)

    def stats(self) -> dict:
        out = {"model": self.alias, "ready": self.ready, "uptime_s": round(time.time() - self.started, 1),
               "requests": self.requests, "tokens_out": self.tokens_out, "searches": self.searches,
               "last": self.last_timings, "n_ctx": self.args.ctx_size}
        if self.longctx is not None:
            out["n_ctx_long"] = self.longctx.capacity
            out["longctx"] = self.longctx.status()
        return out


STATE: State | None = None


def sampling_from(payload: dict):
    from .runtime import SamplingParams

    def num(key, default, cast=float):
        v = payload.get(key)
        if v is None:
            return default
        try:
            return cast(v)
        except (TypeError, ValueError):
            raise RequestError(400, f"'{key}' must be a number") from None
    return SamplingParams(temperature=num("temperature", 0.6), top_k=num("top_k", 20, int), top_p=num("top_p", 0.95),
                          min_p=num("min_p", 0.0), seed=num("seed", -1, int),
                          repetition_penalty=num("repetition_penalty", 1.0))


def max_new_from(payload: dict) -> int | None:
    for key in ("max_completion_tokens", "max_tokens", "n_predict"):
        v = payload.get(key)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                raise RequestError(400, f"'{key}' must be an integer") from None
    return None


def thinking_budget_from(payload: dict) -> int:
    """Most reasoning tokens before ``</think>`` is forced (0 = no limit)."""
    v = payload.get("thinking_budget")
    if v is None:
        v = (payload.get("chat_template_kwargs") or {}).get("thinking_budget")
    if v is None:
        v = STATE.args.thinking_budget
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        raise RequestError(400, "'thinking_budget' must be an integer") from None


_ACCEPTS: dict = {}


def _accepts(fn, name: str) -> bool:
    """Whether a runtime's ``generate`` takes keyword ``name`` (test doubles may not)."""
    key = (getattr(fn, "__func__", fn), name)
    if key not in _ACCEPTS:
        import inspect
        try:
            ps = inspect.signature(fn).parameters
            _ACCEPTS[key] = name in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())
        except (TypeError, ValueError):
            _ACCEPTS[key] = False
    return _ACCEPTS[key]


def system_checkpoint(messages, render, tools, prompt_ids: list[int]) -> list[int]:
    """The token position where the system prompt (with the tool list) ends, when there is one: the runtime
    snapshots it there and keeps it in its cross-conversation prefix cache."""
    if not messages or messages[0].get("role") != "system" or len(messages) < 2:
        return []
    ids = STATE.tokenizer.encode(render(messages[:1], tools, add_generation_prompt=False),
                                 add_special_tokens=False).ids
    return [len(ids)] if 0 < len(ids) < len(prompt_ids) and prompt_ids[:len(ids)] == ids else []


def checkpoint_tokens(plan, render, tools, prompt_ids: list[int]) -> list[int]:
    """Token positions of the long-context plan's stable prefixes (the system prompt, the end of the last user
    message), kept only where they really are a prefix of the prompt's tokens."""
    out = []
    for k in plan.checkpoint_msgs:
        if not 0 < k < len(plan.messages):
            continue
        ids = STATE.tokenizer.encode(render(plan.messages[:k], tools, add_generation_prompt=False),
                                     add_special_tokens=False).ids
        if 0 < len(ids) < len(prompt_ids) and prompt_ids[:len(ids)] == ids:
            out.append(len(ids))
    return out


# ---------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MimiCat"

    def log_message(self, fmt, *args):
        if urlparse(self.path).path not in ("/health", "/v1/health"):
            sys.stderr.write("%s %s %s\n" % (self.command, urlparse(self.path).path, args[1] if len(args) > 1 else ""))

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth(self) -> None:
        import secrets
        key = STATE.api_key
        if not key:
            return
        h = self.headers.get("Authorization", "")
        got = h[7:].strip() if h.lower().startswith("bearer ") else self.headers.get("X-Api-Key", "")
        if not secrets.compare_digest(got.encode(), key.encode()):
            raise RequestError(401, "Invalid API Key", "authentication_error")

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, ValueError) as exc:
            raise RequestError(400, f"invalid JSON body: {exc}") from None
        if not isinstance(data, dict):
            raise RequestError(400, "JSON body must be an object")
        return data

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
                self._send_json(200, {"object": "list", "data": [{"id": STATE.alias, "object": "model",
                                                                  "created": int(STATE.started),
                                                                  "owned_by": "mimicat"}]})
            elif path in ("/stats", "/metrics"):
                self._send_json(200, STATE.stats())
            else:
                raise RequestError(404, f"File Not Found: {path}", "not_found_error")
        except RequestError as err:
            self._send_json(err.status, err.body())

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
                self._completion(payload)
            else:
                raise RequestError(404, f"File Not Found: {path}", "not_found_error")
        except RequestError as err:
            self._send_json(err.status, err.body())
        except BrokenPipeError:
            pass
        except Exception as exc:  # pragma: no cover
            import traceback
            traceback.print_exc()
            try:
                self._send_json(500, RequestError(500, f"internal error: {exc}", "server_error").body())
            except Exception:  # noqa: BLE001
                pass

    # ---- core
    def _generate(self, prompt_ids: list[int], payload: dict, on_text=None, max_new: int | None = None,
                  checkpoints=(), thinking: bool = False):
        """Generate; with ``thinking`` and a thinking budget (request ``thinking_budget`` or
        ``chat_template_kwargs.thinking_budget``, default ``--thinking-budget``), reasoning that reaches the budget
        is closed with ``</think>`` and the answer follows (the continuation reuses the whole prefix)."""
        rt = STATE.runtime
        n_ctx = STATE.args.ctx_size
        if len(prompt_ids) >= n_ctx - 4:
            raise RequestError(400, f"request ({len(prompt_ids)} tokens) exceeds the context size ({n_ctx})",
                               "exceed_context_size_error", n_prompt_tokens=len(prompt_ids), n_ctx=n_ctx)
        budget = n_ctx - len(prompt_ids) - 4
        max_new = budget if max_new is None or max_new < 0 else min(max_new, budget)
        stops = payload.get("stop") or []
        stops = [stops] if isinstance(stops, str) else list(stops)
        stream = TextStream(STATE.tokenizer, stops + ["<role>"])

        def on_token(tid):
            stream.add(tid)
            if on_text is not None:
                piece = stream.pending()
                if piece and on_text(piece) is False:
                    return False
            return False if stream.hit_stop else None

        extra = {"checkpoints": list(checkpoints)} if checkpoints and _accepts(rt.generate, "checkpoints") else {}
        think_budget = thinking_budget_from(payload) if thinking else 0
        first = think_budget if 0 < think_budget < max_new else max_new
        cut = False
        with STATE.lock:
            params = sampling_from(payload)
            out, st = rt.generate(prompt_ids, params, max_new_tokens=first, stop_ids=STATE.stop_ids,
                                  on_token=on_token, **extra)
            if first < max_new and st.finish_reason == "length" and "</think>" not in stream.text \
                    and not stream.hit_stop:
                cut = True                                   # out of thinking budget: close it, then answer
                close = STATE.tokenizer.encode("\n</think>\n\n", add_special_tokens=False).ids
                stopped = any([on_token(t) is False for t in close])
                rest = max_new - len(out) - len(close)
                if not stopped and rest > 0:
                    out2, st2 = rt.generate(list(prompt_ids) + list(out) + close, params, max_new_tokens=rest,
                                            stop_ids=STATE.stop_ids, on_token=on_token)
                    st.completion_tokens += len(close) + st2.completion_tokens
                    st.decode_s += st2.prefill_s + st2.decode_s
                    st.finish_reason = st2.finish_reason
        if stream.hit_stop:
            st.finish_reason = "stop"
        tail = stream.final()
        if on_text is not None and tail:
            on_text(tail)
        STATE.requests += 1
        STATE.tokens_out += st.completion_tokens
        STATE.last_timings = {"prompt_n": st.prompt_tokens, "prompt_reused": st.reused_tokens,
                              "prompt_ms": round(st.prefill_s * 1000, 1), "predicted_n": st.completion_tokens,
                              "predicted_ms": round(st.decode_s * 1000, 1),
                              "predicted_per_second": round(st.decode_tps, 2)}
        if cut:
            STATE.last_timings["thinking_budget_hit"] = think_budget
        sys.stderr.write(f"[deepinfer] prompt {st.prompt_tokens} (reused {st.reused_tokens}) {st.prefill_s:.2f}s, "
                         f"gen {st.completion_tokens} tok {st.decode_s:.2f}s ({st.decode_tps:.1f} tok/s), "
                         f"{st.finish_reason}\n")
        return stream.text, st

    def _chat(self, payload: dict) -> None:
        if int(payload.get("n", 1) or 1) != 1:
            raise RequestError(400, "only n=1 is supported")
        messages = normalise_messages(payload.get("messages"))
        if STATE.args.default_system and not any(m.get("role") == "system" for m in messages):
            first = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
            lang = "ja" if re.search(r"[぀-ヿ]", first) else "zh" if re.search(r"[一-鿿]", first) else "en"
            messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM[lang]})
        kwargs = payload.get("chat_template_kwargs") or {}
        thinking = bool(kwargs.get("enable_thinking", STATE.args.thinking))
        client_tools = payload.get("tools") if payload.get("tool_choice") != "none" else None
        use_search = STATE.search is not None and bool(payload.get("web_search", STATE.args.web_search_default))
        tools = list(client_tools or [])
        if use_search and not any((t.get("function") or {}).get("name") == "web_search" for t in tools):
            tools.append(WEB_SEARCH_TOOL)
        client_names = {(t.get("function") or {}).get("name") for t in client_tools or []}

        def render(msgs, tls=None, add_generation_prompt=True):
            return STATE.template.render(msgs, tools=tls or None, add_generation_prompt=add_generation_prompt,
                                         enable_thinking=thinking)
        plan = None
        if STATE.longctx is not None and payload.get("long_context", True) is not False:
            conv_id = payload.get("conversation_id") or payload.get("session_id") or \
                (payload.get("metadata") or {}).get("conversation_id")
            plan = STATE.longctx.prepare(messages, tools or None, render, conv_id=conv_id, agent=bool(client_tools))
            if plan is not None:
                messages = plan.messages
                tools += [t for t in plan.tools if t["function"]["name"] not in client_names]
        cid, created, model = "chatcmpl-" + uuid.uuid4().hex, int(time.time()), STATE.alias
        max_new = max_new_from(payload)
        streaming = bool(payload.get("stream"))
        sse = None
        if streaming:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def sse(delta, finish=None, extra=None):
                obj = {"choices": [{"finish_reason": finish, "index": 0, "delta": delta}], "created": created,
                       "id": cid, "model": model, "system_fingerprint": SYSTEM_FINGERPRINT,
                       "object": "chat.completion.chunk", **(extra or {})}
                try:
                    self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError):
                    return False
            sse({"role": "assistant", "content": None})

        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        reasoning_all, searches = [], []
        for round_ in range(STATE.args.max_tool_rounds + 1):
            text = render(messages, tools)
            prompt_ids = STATE.tokenizer.encode(text, add_special_tokens=False).ids
            checkpoints = ()
            if round_ == 0:                 # stable prefixes: the system prompt + tools (shared across sessions)
                checkpoints = checkpoint_tokens(plan, render, tools, prompt_ids) if plan is not None else \
                    system_checkpoint(messages, render, tools, prompt_ids)
            router = StreamRouter(thinking)

            def on_text(piece):
                if sse is None:
                    return None
                for kind, t in router.feed(piece):
                    if not sse({"reasoning_content": t} if kind == "reasoning" else {"content": t}):
                        return False
                return None
            out_text, st = self._generate(prompt_ids, payload, on_text=on_text if streaming else None,
                                          max_new=max_new, checkpoints=checkpoints, thinking=thinking)
            usage["prompt_tokens"] = st.prompt_tokens
            usage["completion_tokens"] += st.completion_tokens
            content, reasoning = split_reasoning(out_text, thinking)
            if reasoning:
                reasoning_all.append(reasoning)
            content, calls = parse_tool_calls(content, tools) if tools else (content, [])
            server_side = set()
            if use_search and "web_search" not in client_names:
                server_side.add("web_search")
            if plan is not None and plan.tools:
                from .longctx import CONTEXT_TOOL_NAMES
                server_side |= CONTEXT_TOOL_NAMES - client_names
            builtin = [c for c in calls if c["name"] in server_side]
            external = [c for c in calls if c not in builtin]
            if builtin and not external and round_ < STATE.args.max_tool_rounds:
                messages.append({"role": "assistant", "content": content, "reasoning_content": reasoning or "",
                                 "tool_calls": builtin})
                for c in builtin:
                    if c["name"] == "web_search":
                        q = str(c["arguments"].get("query", "")).strip()
                        result = STATE.search(q, guess_lang(q)) if q else "(empty query)"
                        STATE.searches += 1
                        searches.append({"query": q, "chars": len(result)})
                    else:
                        q = str(c["arguments"].get("query", c["arguments"].get("chunk", ""))).strip()
                        result = plan.run_tool(c["name"], c["arguments"]) or "(no result)"
                    messages.append({"role": "tool", "name": c["name"], "content": result})
                    if sse is not None:
                        sse({"reasoning_content": f"\n[{c['name']}] {q}\n"})
                continue
            finish = "tool_calls" if external else st.finish_reason
            break
        final_extra = {"usage": {**usage, "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"]},
                       "timings": {**STATE.last_timings, "searches": searches}}
        if plan is not None:
            final_extra["timings"]["longctx"] = plan.info
        if sse is not None:
            if external:
                sse({"tool_calls": [{"index": i, **c} for i, c in enumerate(openai_calls(external))]})
            sse({}, finish, final_extra)
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        message = {"role": "assistant", "content": content}
        if external:
            message = {"role": "assistant", "content": content or None, "tool_calls": openai_calls(external)}
        if reasoning_all:
            message["reasoning_content"] = "\n\n".join(reasoning_all)
        self._send_json(200, {"choices": [{"finish_reason": finish, "index": 0, "message": message}],
                              "created": created, "model": model, "system_fingerprint": SYSTEM_FINGERPRINT,
                              "object": "chat.completion", "id": cid, **final_extra})

    def _completion(self, payload: dict) -> None:
        prompt = payload.get("prompt", "")
        if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
            ids = [int(t) for t in prompt]
        elif isinstance(prompt, str) and prompt:
            ids = STATE.tokenizer.encode(prompt, add_special_tokens=False).ids
        else:
            raise RequestError(400, "'prompt' must be a non-empty string or an array of token ids")
        text, st = self._generate(ids, payload, max_new=max_new_from(payload))
        self._send_json(200, {"choices": [{"finish_reason": st.finish_reason, "index": 0, "text": text}],
                              "created": int(time.time()), "model": STATE.alias, "object": "text_completion",
                              "id": "cmpl-" + uuid.uuid4().hex,
                              "usage": {"prompt_tokens": st.prompt_tokens, "completion_tokens": st.completion_tokens,
                                        "total_tokens": st.prompt_tokens + st.completion_tokens}})


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="deepinfer-ling3-server", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True, help="Ling-3.0 checkpoint directory (int4 or BF16)")
    ap.add_argument("--adapter", default=None,
                    help="MimiCat LoRA: an adapter directory or a trainer ckpt-*.pt (applied at load, exact)")
    ap.add_argument("--meta", default=None, help="tokenizer / chat template folder (default: the model dir)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8450)
    ap.add_argument("--api-key", default=os.environ.get("DEEPINFER_API_KEY", ""))
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--alias", default="mimicat-v1")
    ap.add_argument("-c", "--ctx-size", type=int, default=32768)
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--expert-budget", type=float, default=None, help="GiB of int4 experts kept on the device")
    ap.add_argument("--thinking", action="store_true", help="enable_thinking default (per request overridable)")
    ap.add_argument("--thinking-budget", type=int, default=0,
                    help="default most reasoning tokens before </think> is forced (0 = no limit; per request: "
                         "thinking_budget)")
    ap.add_argument("--web-search", default=None, help="SearXNG base URL, e.g. http://127.0.0.1:18888")
    ap.add_argument("--web-search-default", action="store_true", help="offer web_search unless a request opts out")
    ap.add_argument("--max-tool-rounds", type=int, default=4)
    ap.add_argument("--default-system", action="store_true",
                    help="give requests without a system prompt MimiCat's identity sentence (in the user's language)")
    lc = ap.add_argument_group("long context (conversations longer than -c, up to --longctx-capacity tokens)")
    lc.add_argument("--no-long-context", dest="long_context", action="store_false",
                    help="reject over-long prompts (exceed_context_size_error) instead of windowing them")
    lc.add_argument("--longctx-window", type=int, default=0,
                    help="prompt tokens per long-context request incl. the reserve (default: -c)")
    lc.add_argument("--longctx-recall", type=int, default=4096, help="tokens of recalled archive per request")
    lc.add_argument("--longctx-reserve", type=int, default=4096, help="tokens kept free for the reply")
    lc.add_argument("--longctx-capacity", type=int, default=10_000_000, help="largest conversation accepted")
    lc.add_argument("--longctx-dir", default=None, help="keep conversation indexes here (default: in memory)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    global STATE
    STATE = State(args)
    if args.api_key_file:
        STATE.api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    elif args.api_key:
        STATE.api_key = args.api_key
    _Server.address_family = __import__("socket").AF_INET6 if ":" in args.host else __import__("socket").AF_INET
    httpd = _Server((args.host, args.port), Handler)
    print(f"[deepinfer] listening on {args.host}:{args.port} (loading model ...)", flush=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        STATE.load()
    except Exception:  # noqa: BLE001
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
