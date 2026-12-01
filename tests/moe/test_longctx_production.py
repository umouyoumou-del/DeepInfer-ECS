"""Production-grade tests for 10M long-context pipeline (latent locate + hierarchical server + HTTP ops)."""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from deepinfer.cli import serve
from deepinfer.moe.hierarchical_service import HierarchicalChat, QueueFullError


class _ToyTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


def _drain(events, timeout: float = 10.0) -> list[dict]:
    out = []
    while True:
        ev = events.get(timeout=timeout)
        out.append(ev)
        if ev.get("event") in ("done", "error"):
            return out


def test_hierarchical_wal_lazy_text_lru_cache_and_invalidation(tmp_path) -> None:
    idx_path = tmp_path / "prod_10m.sqlite"
    chat = HierarchicalChat(
        None,
        _ToyTokenizer(),
        index_path=idx_path,
        capacity=10_000_000,
        max_queue_size=8,
        query_cache_size=16,
    )
    try:
        # Verify WAL mode enabled for file-backed SQLite index
        mode = chat.con.execute("PRAGMA journal_mode").fetchone()[0].lower()
        assert mode == "wal"

        # Incremental ingests must NOT eagerly materialize self._text_cache
        for i in range(25):
            chat.add_text(f"Document block {i}: filler line.\n", f"doc_{i}.txt")
        assert chat._text_cache is None
        chat.add_text("The special magic number for crimson otter is: 9182736.\n", "needle.txt")
        assert chat._text_cache is None

        # First ask: cache miss -> fast path hit
        ev1 = _drain(chat.ask("What is the special magic number for crimson otter?"))
        done1 = ev1[-1]
        assert done1["event"] == "done"
        assert done1["final"] == "9182736"
        assert done1["cache_hit"] is False

        # Second identical ask: served from LRU cache
        ev2 = _drain(chat.ask("What is the special magic number for crimson otter?"))
        done2 = ev2[-1]
        assert done2["event"] == "done"
        assert done2["final"] == "9182736"
        assert done2["cache_hit"] is True

        m = chat.metrics_snapshot()
        assert m["total_requests"] == 2
        assert m["cache_hits"] == 1
        assert m["fast_path_hits"] == 1
        assert m["ingests"] == 26
        assert m["query_cache_entries"] == 1

        # Ingest invalidates query cache
        chat.add_text("Extra trailing paragraph.\n", "extra.txt")
        assert chat.metrics_snapshot()["query_cache_entries"] == 0
    finally:
        chat.close()


def test_hierarchical_backpressure_queue_full(tmp_path) -> None:
    chat = HierarchicalChat(
        None,
        _ToyTokenizer(),
        index_path=tmp_path / "bp.sqlite",
        capacity=1_000_000,
        max_queue_size=1,
        query_cache_size=0,
    )
    try:
        # Simulate saturated queue by holding lock and setting queued == max_queue_size
        with chat.lock:
            chat.queued = 1
        assert chat.is_ready() is False
        with pytest.raises(QueueFullError):
            chat.ask("Any question")
        assert chat.metrics_snapshot()["rejected_queue_full"] == 1
        with chat.lock:
            chat.queued = 0
        assert chat.is_ready() is True
    finally:
        chat.close()


def test_http_healthz_readyz_metrics_and_429(tmp_path) -> None:
    chat = HierarchicalChat(
        None,
        _ToyTokenizer(),
        index_path=tmp_path / "http.sqlite",
        capacity=10_000_000,
        max_queue_size=4,
    )
    chat.add_text("The special magic number for silver fox is: 5544332.\n", "fox.txt")
    prev_service, prev_key = serve.SERVICE, serve.KEY
    serve.SERVICE = chat
    serve.KEY = ""
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/healthz")
        r = conn.getresponse()
        assert r.status == 200
        assert json.loads(r.read())["status"] == "ok"

        conn.request("GET", "/readyz")
        r = conn.getresponse()
        assert r.status == 200
        assert json.loads(r.read())["status"] == "ready"

        conn.request("GET", "/metrics")
        r = conn.getresponse()
        body = r.read().decode("utf-8")
        assert r.status == 200
        assert "deepinfer_longctx_context_tokens" in body
        assert "deepinfer_longctx_latency_p95_ms" in body

        # Trigger HTTP 429 when queue saturated
        with chat.lock:
            chat.queued = chat.max_queue_size
        conn.request(
            "POST",
            "/ask",
            body=json.dumps({"question": "What is the special magic number for silver fox?"}),
            headers={"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        r.read()
        assert r.status == 429
        assert r.getheader("Retry-After") == "5"
        with chat.lock:
            chat.queued = 0
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        serve.SERVICE, serve.KEY = prev_service, prev_key
        chat.close()


def test_latent_locate_auto_tuning_and_lbm_dtype_selection() -> None:
    torch = pytest.importorskip("torch")
    from deepinfer.moe import latent_locate

    assert latent_locate.auto_kernel_config(256) == (32, 32, 4, 2)
    assert latent_locate.auto_kernel_config(4096) == (32, 32, 4, 1)
    assert latent_locate.auto_kernel_config(4096, fast_tile=True) == (64, 64, 8, 1)

    cpu = torch.device("cpu")
    assert latent_locate._resolve_lbm_dtype("fp32", 160_000, 4096, cpu) == torch.float32
    assert latent_locate._resolve_lbm_dtype("bf16", 100, 64, cpu) == torch.bfloat16
    assert latent_locate._resolve_lbm_dtype("auto", 100, 64, cpu) == torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        cuda = torch.device("cuda")
        # 10M blocks (156,282) x 4,768 rows x 4 bytes > 256 MiB -> auto selects bfloat16 (halving VRAM)
        assert latent_locate._resolve_lbm_dtype("auto", 156_282, 4768, cuda) == torch.bfloat16


def test_latent_locate_cuda_bf16_lbm_parity() -> None:
    torch = pytest.importorskip("torch")
    from deepinfer.moe import latent_locate
    from deepinfer.moe.latent_mla import (
        DualChunkPositions,
        LatentKVCache,
        LatentRope,
        MLAWeights,
        extent_regions,
    )

    if not latent_locate.available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA + Triton + bf16")

    torch.manual_seed(7)
    device = torch.device("cuda")

    class _Attn:
        num_heads = 4
        qk_nope_head_dim = 128
        qk_rope_head_dim = 64
        v_head_dim = 128
        softmax_scale = 192**-0.5

        def __init__(self) -> None:
            self.kv_b_proj = torch.nn.Linear(512, 4 * 256, bias=False, device=device, dtype=torch.float16)
            torch.nn.init.normal_(self.kv_b_proj.weight, std=0.05)

    weights = MLAWeights.from_attention(_Attn())
    rope = LatentRope(1.0 / (10000 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64)))
    positions = DualChunkPositions(trained=1024, chunk=768)
    length, n = 4096, 32
    cache = LatentKVCache(num_layers=1, capacity=length + n, gpu_tokens=length + n, kv_dtype="fp8", device=device)
    latent = torch.randn(length, 512, device=device, dtype=torch.float16)
    pe = rope.apply(torch.randn(length, 64, device=device), positions.key_positions(torch.arange(length, device=device)))
    cache.write(0, 0, latent, pe)
    q_nope = torch.randn(n, 4, 128, device=device, dtype=torch.float16)
    q_pe_raw = torch.randn(n, 4, 64, device=device, dtype=torch.float16)
    own_latent = torch.randn(n, 512, device=device, dtype=torch.float16)
    own_pe = rope.apply(
        torch.randn(n, 64, device=device), positions.key_positions(torch.arange(length, length + n, device=device))
    ).half()
    regions = extent_regions([(0, length, 0)], length, positions)
    blocks = -(-length // 64)

    out32, mass32 = latent_locate.locate_attention(
        weights, cache, 0, q_nope, q_pe_raw, own_latent, own_pe, length, regions,
        positions=positions, rope=rope, length=length, blocks=blocks, lbm_dtype="fp32",
    )
    out16, mass16 = latent_locate.locate_attention(
        weights, cache, 0, q_nope, q_pe_raw, own_latent, own_pe, length, regions,
        positions=positions, rope=rope, length=length, blocks=blocks, lbm_dtype="bf16",
    )
    assert torch.allclose(out32.float(), out16.float(), atol=1e-4, rtol=1e-3)
    assert torch.allclose(mass32, mass16, atol=1e-4, rtol=2e-2)
    top16_fp32 = torch.topk(mass32, k=16).indices.tolist()
    top16_bf16 = torch.topk(mass16, k=16).indices.tolist()
    assert len(set(top16_fp32) & set(top16_bf16)) >= 15
