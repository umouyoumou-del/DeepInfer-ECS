"""OpenAI-compatible HTTP front-end for the native Qwen3.5 runtime.

    python -m deepinfer.qwen35.serve --model /opt/diq/models/Nyx-RP-9B-Instruct-2608-v1.Q4_K_M.gguf \
        --meta /opt/diq/meta/nyx-rp-9b --host 0.0.0.0 --port 8080 --api-key SECRET

Routes:
    GET  /                       small chat page
    GET  /health                 {"status":"ok", ...}
    GET  /v1/models              OpenAI model list
    POST /v1/chat/completions    OpenAI chat (stream=true -> SSE)
    POST /v1/completions         OpenAI legacy completion
    GET  /stats                  load/throughput counters
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .longctx import LongContext, build_prompt

PAGE = """<!doctype html><meta charset="utf-8"><title>DeepInfer · Qwen3.5</title>
<style>body{font:15px/1.5 system-ui;max-width:820px;margin:32px auto;padding:0 16px}
#log{white-space:pre-wrap;border:1px solid #ddd;border-radius:8px;padding:12px;min-height:320px}
textarea{width:100%;height:70px;font:inherit}button{padding:8px 16px;margin-top:8px}</style>
<h2>DeepInfer-ECS · <span id="model">loading</span></h2>
<textarea id="q" placeholder="说点什么…"></textarea><br>
<button onclick="send()">发送</button> <span id="st"></span>
<div id="log"></div>
<script>
const log = document.getElementById('log');
async function send(){
  const q = document.getElementById('q').value; if(!q) return;
  log.textContent += '\\n>>> ' + q + '\\n'; document.getElementById('q').value='';
  const st = document.getElementById('st'); st.textContent='生成中…';
  const r = await fetch('v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
     body: JSON.stringify({model:'x', stream:true, messages:[{role:'user',content:q}]})});
  const rd = r.body.getReader(); const dec = new TextDecoder();
  let buf='';
  while(true){ const {done,value}=await rd.read(); if(done) break;
    buf += dec.decode(value,{stream:true});
    const lines = buf.split('\\n'); buf = lines.pop();
    for(const line of lines){ if(!line.startsWith('data: ')) continue;
      const d = line.slice(6); if(d === '[DONE]') continue;
      try{ const j = JSON.parse(d); const t = j.choices?.[0]?.delta?.content; if(t) log.textContent += t; }catch(e){}
    }
    log.scrollTop = log.scrollHeight;
  }
  st.textContent=''; log.textContent += '\\n';
}
fetch('health').then(r=>r.json()).then(j=>{document.getElementById('model').textContent=j.model+'  ('+j.backend+')';});
</script>
"""


class ServerState:
    def __init__(self, runtime, model_id: str, api_key: str, backend: str, longctx=None):
        self.longctx = longctx
        self.runtime = runtime
        self.model_id = model_id
        self.api_key = api_key
        self.backend = backend
        self.lock = threading.Lock()
        self.started = time.time()
        self.requests = 0
        self.tokens_out = 0

    def stats(self) -> dict:
        cache_bytes = self.runtime.cache.nbytes()
        return {
            "model": self.model_id,
            "backend": self.backend,
            "uptime_s": round(time.time() - self.started, 1),
            "requests": self.requests,
            "tokens_out": self.tokens_out,
            "ctx_used": self.runtime.cache.length,
            "kv_bytes": cache_bytes,
            "load_s": round(self.runtime.load_seconds, 2),
            "layers_gpu": sum(1 for d in self.runtime.layer_device if d.type == "cuda"),
            "layers_cpu": sum(1 for d in self.runtime.layer_device if d.type == "cpu"),
            "longctx": self.longctx.status() if self.longctx else None,
        }


STATE: ServerState | None = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        if not urlparse(self.path).path.startswith(("/health", "/stats")):
            sys.stderr.write("%s %s\n" % (self.command, urlparse(self.path).path))

    # ---------------- helpers
    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        text = None
        for codec in ("utf-8", "gbk", "latin-1"):
            try:
                text = raw.decode(codec)
                break
            except UnicodeDecodeError:
                continue
        text = text if text is not None else raw.decode("utf-8", "replace")
        try:
            return json.loads(text or "{}")
        except json.JSONDecodeError:
            return {}

    def _auth_ok(self) -> bool:
        if not STATE or not STATE.api_key:
            return True
        header = self.headers.get("Authorization", "")
        key = header[7:].strip() if header.lower().startswith("bearer ") else ""
        if not key:
            key = parse_qs(urlparse(self.path).query).get("key", [""])[0]
        if secrets.compare_digest(key, STATE.api_key):
            return True
        self._json(HTTPStatus.UNAUTHORIZED, {"error": {"message": "invalid api key"}})
        return False

    def _sse(self, chunk: dict) -> None:
        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
        self.wfile.flush()

    # ---------------- routes
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/health":
            self._json(200, {"status": "ok", **(STATE.stats() if STATE else {})})
            return
        if path == "/stats":
            self._json(200, STATE.stats() if STATE else {})
            return
        if path == "/status":
            payload = STATE.stats() if STATE else {}
            if STATE and STATE.longctx:
                payload["longctx"] = STATE.longctx.status()
            self._json(200, payload)
            return
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": [{
                "id": STATE.model_id if STATE else "qwen3.5",
                "object": "model", "created": int(time.time()), "owned_by": "deepinfer-sm86",
            }]})
            return
        self._json(404, {"error": {"message": f"no route {path}"}})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if not self._auth_ok():
            return
        payload = self._body()
        if path == "/v1/chat/completions":
            self._chat(payload)
        elif path == "/v1/completions":
            self._completion(payload)
        elif path == "/ingest":
            self._ingest(payload)
        elif path == "/ask":
            self._ask(payload)
        elif path == "/reset":
            if STATE.longctx:
                STATE.longctx.reset()
            self._json(200, {"ok": True})
        elif path == "/prof":
            with STATE.lock:
                self._json(200, {"table": STATE.runtime.profile_step(3)})
        elif path == "/bench":
            n = int(parse_qs(urlparse(self.path).query).get("n", ["6"])[0])
            with STATE.lock:
                self._json(200, STATE.runtime.bench(n))
        else:
            self._json(404, {"error": {"message": f"no route {path}"}})

    # ---------------- long context
    def _ingest(self, payload: dict) -> None:
        if not STATE.longctx:
            self._json(503, {"error": {"message": "long context index not configured"}})
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        name = parse_qs(urlparse(self.path).query).get("name", ["text"])[0]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = payload.get("text") or ""
        if not text and payload.get("text"):
            text = payload["text"]
        added = STATE.longctx.add(text, name)
        self._json(200, {"ok": True, "chunks_added": added, **STATE.longctx.status()})

    def _ask(self, payload: dict) -> None:
        if not STATE.longctx:
            self._json(503, {"error": {"message": "long context index not configured"}})
            return
        rt = STATE.runtime
        question = payload.get("question") or payload.get("q") or ""
        top_k = int(payload.get("top_k", 6))
        max_new = int(payload.get("max_tokens", 256))
        hits = STATE.longctx.search(question, top_k=top_k)
        messages = build_prompt(question, hits, max_chars=int(payload.get("evidence_chars", 6000)))
        ids = rt.chat_ids(messages)
        with STATE.lock:
            rt.cache.reset()
            new = rt.generate_ids(ids, max_new_tokens=max_new,
                                  temperature=float(payload.get("temperature", 0.3)),
                                  top_k=int(payload.get("top_k_gen", 40)),
                                  top_p=float(payload.get("top_p", 0.9)),
                                  stop_ids=rt.eos_ids(), reset_cache=False)
            answer = rt.decode(new)
            STATE.requests += 1
            STATE.tokens_out += len(new)
        self._json(200, {"answer": answer, "hits": [h.as_dict() for h in hits],
                         "prompt_tokens": len(ids), "completion_tokens": len(new)})

    # ---------------- handlers
    def _prompt_and_stop(self, payload: dict) -> tuple[list[int], list[int]]:
        rt = STATE.runtime
        messages = payload.get("messages")
        if messages:
            ids = rt.chat_ids(messages)
        else:
            ids = rt.encode(payload.get("prompt") or "")
        stop = payload.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stop_ids: list[int] = []
        for item in stop:
            if item:
                enc = rt.encode(item)
                if len(enc) == 1:
                    stop_ids.append(enc[0])
        return ids, stop_ids or rt.eos_ids()

    def _chat(self, payload: dict) -> None:
        rt = STATE.runtime
        ids, stop_ids = self._prompt_and_stop(payload)
        max_new = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 512)
        temperature = float(payload.get("temperature", 0.7))
        top_p = float(payload.get("top_p", 0.95))
        top_k = int(payload.get("top_k", 40))
        stream = bool(payload.get("stream"))
        chat_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        model_id = payload.get("model") or STATE.model_id

        with STATE.lock:
            rt.cache.reset()
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                first = {"id": chat_id, "object": "chat.completion.chunk", "created": created,
                         "model": model_id, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                self._sse(first)
                emitted = 0

                def on_token(tok: int) -> None:
                    nonlocal emitted
                    emitted += 1
                    piece = rt.decode([tok])
                    self._sse({"id": chat_id, "object": "chat.completion.chunk", "created": created,
                               "model": model_id,
                               "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})

                rt.generate_ids(ids, max_new_tokens=max_new, temperature=temperature, top_p=top_p,
                                top_k=top_k, stop_ids=stop_ids, on_token=on_token, reset_cache=False)
                self._sse({"id": chat_id, "object": "chat.completion.chunk", "created": created,
                           "model": model_id,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                STATE.requests += 1
                STATE.tokens_out += emitted
                return

            new = rt.generate_ids(ids, max_new_tokens=max_new, temperature=temperature, top_p=top_p,
                                  top_k=top_k, stop_ids=stop_ids, reset_cache=False)
            text = rt.decode(new)
            STATE.requests += 1
            STATE.tokens_out += len(new)
        self._json(200, {
            "id": chat_id, "object": "chat.completion", "created": created, "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(new),
                      "total_tokens": len(ids) + len(new)},
        })

    def _completion(self, payload: dict) -> None:
        rt = STATE.runtime
        ids, stop_ids = self._prompt_and_stop(payload)
        max_new = int(payload.get("max_tokens") or 256)
        with STATE.lock:
            rt.cache.reset()
            new = rt.generate_ids(ids, max_new_tokens=max_new,
                                  temperature=float(payload.get("temperature", 0.7)),
                                  top_k=int(payload.get("top_k", 40)),
                                  top_p=float(payload.get("top_p", 0.95)),
                                  stop_ids=stop_ids, reset_cache=False)
            text = rt.decode(new)
            STATE.requests += 1
            STATE.tokens_out += len(new)
        self._json(200, {
            "id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion", "created": int(time.time()),
            "model": payload.get("model") or STATE.model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(new),
                      "total_tokens": len(ids) + len(new)},
        })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="deepinfer-qwen35-serve", description=__doc__)
    parser.add_argument("-m", "--model", required=True, help="path to a qwen35 GGUF")
    parser.add_argument("--meta", default=None, help="folder with tokenizer.json / tokenizer_config.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--api-key", "--key", dest="api_key", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--gpu-layers", default="auto", help="int, 'auto' or 'all'")
    parser.add_argument("--quant", default="auto", choices=("auto", "w4a16", "none"),
                        help="int4 W-matrix weights via DeepInfer's SM86 GEMV kernels")
    parser.add_argument("--enable-thinking", action="store_true", help="let the chat template think first")
    parser.add_argument("--index", default="/opt/diq/longctx.sqlite", help="SQLite FTS5 index for /ingest + /ask")
    args = parser.parse_args(argv)

    import torch

    from .runtime import Qwen35GGUFRuntime

    global STATE
    gpu_layers: int | str = args.gpu_layers
    if isinstance(gpu_layers, str) and gpu_layers.isdigit():
        gpu_layers = int(gpu_layers)
    rt = Qwen35GGUFRuntime(args.model, meta_dir=args.meta, device=args.device, dtype=args.dtype,
                           max_seq=args.ctx_size, gpu_layers=gpu_layers, quant=args.quant)
    rt.chat_template_kwargs = {"enable_thinking": bool(args.enable_thinking)}
    # Keep the loader multi-threaded (dequant + int4 packing is CPU work), but pin
    # decode to one thread: OpenMP fan-out on [1, 4096] ops costs ~30 us per
    # ATen dispatch here and the kernels are GPU-bound anyway.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model_id = Path(args.model).stem
    key = args.api_key
    if not key and args.host not in ("127.0.0.1", "localhost", "::1"):
        key = secrets.token_urlsafe(16)
    longctx = LongContext(Path(args.index)) if args.index else None
    STATE = ServerState(rt, model_id, key, backend=f"deepinfer-qwen35/{rt.device}/"
                         f"{str(rt.dtype).replace('torch.', '')}", longctx=longctx)
    host = args.host
    if ":" in host:                      # IPv6 / dual-stack
        import socket as _socket

        class _V6Server(ThreadingHTTPServer):
            address_family = _socket.AF_INET6

        httpd = _V6Server((host, args.port), Handler)
    else:
        httpd = ThreadingHTTPServer((host, args.port), Handler)
    print(f"deepinfer qwen35 server: http://{args.host}:{args.port}/  model={model_id}")
    if key:
        print(f"api key: {key}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
