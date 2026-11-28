"""Streamed prefill vs the resident cache: same KV bytes, same logits, also across a resume.

Encodes one document twice with bounded encoding and DCA, as the 10M run will:

1. ``DeepSeekLongContext`` with every slot in VRAM (the reference path);
2. ``StreamingLongContext`` - a GPU ring plus layer files - stopped after ``--split`` tokens,
   closed, reopened with :meth:`resume` and run to the end.

Then every layer file is read back and compared byte for byte with the reference cache's
latent / scale / pe, and the final logits bit for bit.  Prints per-block timings of both.

    python scripts/a2_stream_check.py --tokens 131072 --split 49152 --kv-dir /root/di_work/lc10m/check_kv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from needle_longctx import MODELS  # noqa: E402

from deepinfer.longctx_suite import haystack_tokens  # noqa: E402
from deepinfer.moe.deepseek_longctx import DeepSeekLongContext  # noqa: E402
from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime  # noqa: E402
from deepinfer.moe.latent_mla import DualChunkPositions  # noqa: E402
from deepinfer.moe.latent_stream import LayerFiles, _chunk_views, HostBuffer  # noqa: E402
from deepinfer.moe.streaming_longctx import StreamingLongContext  # noqa: E402

_GIB = 2**30


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--haystack-root", default=os.path.dirname(os.__file__))
    parser.add_argument("--tokens", type=int, default=131072)
    parser.add_argument("--split", type=int, default=49152, help="stop and resume after this many tokens (16K multiple)")
    parser.add_argument("--encode-window", type=int, default=16384)
    parser.add_argument("--kv-dir", required=True)
    parser.add_argument("--expert-cache-mb", type=int, default=0, help="0: experts come from the page cache (no second copy in RAM)")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    gguf, meta, trained = MODELS["coder"]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(args.meta_root, meta), trust_remote_code=True)
    document = [tok.bos_token_id] + haystack_tokens(tok, args.haystack_root, args.tokens - 1)
    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta),
        device="cuda:0", verbose=False, expert_cache_mb=args.expert_cache_mb,
    )
    if rt.expert_store is not None:  # one fixed expert path for both runs
        rt.expert_store.clear_gpu_cache()
        rt.expert_store.set_gpu_cache_active(False)
    positions = DualChunkPositions(trained, trained * 3 // 4, -1)
    report: dict = {"tokens": len(document), "split": args.split, "encode_window": args.encode_window}

    # warm the expert host cache so the timed runs read no weights from disk
    warm = DeepSeekLongContext(rt, capacity=16384 + 8, kv_dtype="fp8", positions=positions,
                               encode_window=args.encode_window)
    warm.prefill(document[:16384])
    del warm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # 1. reference: every slot resident
    reference = DeepSeekLongContext(
        rt, capacity=len(document) + 8, kv_dtype="fp8", positions=positions, encode_window=args.encode_window,
    )
    ticks: list[float] = []
    last = [time.perf_counter()]

    def tick(done, total, elapsed):
        now = time.perf_counter()
        ticks.append(now - last[0])
        last[0] = now

    began = time.perf_counter()
    logits_ref = reference.prefill(document, progress=tick)
    torch.cuda.synchronize()
    report["reference_seconds"] = round(time.perf_counter() - began, 1)
    report["reference_block_seconds"] = [round(t, 2) for t in ticks]
    cache = reference.cache
    n = len(document)
    ref = {
        "latent": cache.gpu_latent[:, :n].view(torch.uint8).cpu(),
        "scale": cache.gpu_scale[:, :n].cpu(),
        "pe": cache.gpu_pe[:, :n].cpu(),
    }
    ref_logits = logits_ref.cpu()
    ref_extents, ref_tokens = [list(e) for e in reference.extents], list(reference.slot_tokens)
    del reference, cache, logits_ref
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"reference: {report['reference_seconds']} s, blocks {report['reference_block_seconds']}", flush=True)

    # 2. streamed, stopped and resumed
    shutil.rmtree(args.kv_dir, ignore_errors=True)
    session = StreamingLongContext(
        rt, capacity=len(document) + 2048, directory=args.kv_dir, kv_dtype="fp8", positions=positions,
        encode_window=args.encode_window, checkpoint_every=2, meta={"check": True},
    )
    ticks.clear()
    last[0] = time.perf_counter()
    began = time.perf_counter()
    session.prefill(document[: args.split], progress=tick)
    session.close()
    del session
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    session = StreamingLongContext.resume(rt, args.kv_dir)
    resumed_at = session.length
    logits_stream = session.prefill(document[resumed_at:], progress=tick)
    torch.cuda.synchronize()
    report["stream_seconds"] = round(time.perf_counter() - began, 1)
    report["stream_block_seconds"] = [round(t, 2) for t in ticks]
    report["resumed_at"] = resumed_at
    report["write_seconds"] = round(session.cache.write_seconds, 1)
    report["writer_wait_seconds"] = round(session.cache.wait_seconds, 2)
    report["ring_gib"] = round(session.cache.gpu_bytes() / _GIB, 2)
    report["disk_reads"] = session.cache.disk_reads
    stream_extents, stream_tokens = [list(e) for e in session.extents], session.slot_tokens.tolist()
    session.close()
    print(f"streamed: {report['stream_seconds']} s, blocks {report['stream_block_seconds']}", flush=True)

    # 3. compare
    files = LayerFiles(args.kv_dir, num_layers=27, capacity=len(document) + 2048, kv_dtype="fp8", create=False)
    chunks = -(-n // files.chunk)
    buffer = HostBuffer(chunks * files.layout["bytes"], pin=False)
    mismatched = []
    for layer in range(27):
        files.read_chunks(layer, 0, memoryview(buffer.array))
        latent, scale, pe = _chunk_views(buffer, files.layout, files.chunk, chunks, "fp8")
        got = {"latent": latent[0:n].view(torch.uint8), "scale": scale[0:n], "pe": pe[0:n]}
        for name in ("latent", "scale", "pe"):
            if not torch.equal(got[name].view(torch.uint8), ref[name][layer].contiguous().view(torch.uint8)):
                mismatched.append(f"{name}[{layer}]")
    files.close()
    buffer.close()
    report["kv_identical"] = not mismatched
    report["kv_mismatched"] = mismatched[:20]
    report["logits_identical"] = bool(torch.equal(ref_logits, logits_stream.cpu()))
    report["logits_sha"] = [digest(ref_logits), digest(logits_stream)]
    report["extents_identical"] = ref_extents == stream_extents
    report["tokens_identical"] = ref_tokens == stream_tokens
    report["kv_sha_layer0_latent"] = digest(ref["latent"][0])
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    ok = report["kv_identical"] and report["logits_identical"] and report["extents_identical"] and report["tokens_identical"]
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
