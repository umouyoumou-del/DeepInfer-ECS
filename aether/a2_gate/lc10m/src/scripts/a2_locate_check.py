"""Batched locate over staged layers vs ``latent_reread.locate`` on a resident cache: bit for bit.

Prefills a document into an all-VRAM ``DeepSeekLongContext`` (fp8, DCA, bounded window) and,
separately, opens the streamed layer files written by ``a2_stream_check.py`` for the same
document (their bytes were checked equal to this cache).  Then the same queries are located
both ways:

* reference: ``latent_reread.locate(session, ids, reduce=..., score_tokens=...)``, one by one;
* batched: ``latent_batch.locate_many`` - every query through each staged layer, the stage
  split between VRAM and pinned RAM at ``--stage-gpu-slots``.

Every mass vector must be identical; also prints the time per staged layer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from needle_longctx import MODELS  # noqa: E402

from deepinfer.longctx_suite import NEUTRAL_PROMPT, haystack_tokens  # noqa: E402
from deepinfer.moe import latent_reread  # noqa: E402
from deepinfer.moe.deepseek_longctx import DeepSeekLongContext  # noqa: E402
from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime  # noqa: E402
from deepinfer.moe.latent_batch import LocateRequest, locate_many  # noqa: E402
from deepinfer.moe.latent_mla import DualChunkPositions  # noqa: E402
from deepinfer.moe.latent_stream import LayerStage  # noqa: E402
from deepinfer.moe.streaming_longctx import StreamingLongContext  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--haystack-root", default=os.path.dirname(os.__file__))
    parser.add_argument("--tokens", type=int, default=131072)
    parser.add_argument("--encode-window", type=int, default=16384)
    parser.add_argument("--kv-dir", required=True)
    parser.add_argument("--stage-gpu-slots", type=int, default=70000)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    gguf, meta, trained = MODELS["coder"]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(args.meta_root, meta), trust_remote_code=True)
    document = [tok.bos_token_id] + haystack_tokens(tok, args.haystack_root, args.tokens - 1)
    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta), device="cuda:0", verbose=False,
    )
    rt.expert_store.clear_gpu_cache()
    rt.expert_store.set_gpu_cache_active(False)
    positions = DualChunkPositions(trained, trained * 3 // 4, -1)

    def enc(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    question = enc("\n\nWhat is the special magic number for crimson otter?\n\nAssistant:")
    long_query = enc("\n\nWhat is the special magic number for crimson otter?\n") + document[5000:5256] + enc("\n\nAssistant:")
    final = enc("\n\nAnswer: 1234567\n\nAssistant:")
    requests = [
        LocateRequest(enc(NEUTRAL_PROMPT), "max", None),
        LocateRequest(question, "max", None),
        LocateRequest(long_query, "max", None),
        LocateRequest(final, "max", list(range(2, 6))),
        LocateRequest(question, "sum", None),
    ]

    session = DeepSeekLongContext(
        rt, capacity=len(document) + 2048, kv_dtype="fp8", positions=positions, encode_window=args.encode_window,
    )
    session.prefill(document)
    torch.cuda.synchronize()
    reference = []
    for request in requests:
        t = time.perf_counter()
        mass = latent_reread.locate(session, request.query_ids, reduce=request.reduce, score_tokens=request.score_tokens)
        torch.cuda.synchronize()
        reference.append((mass.cpu(), time.perf_counter() - t))
        print(f"reference locate {len(request.query_ids)} tokens ({request.reduce}): {reference[-1][1]:.1f} s", flush=True)
    del session
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    streamed = StreamingLongContext.resume(rt, args.kv_dir)
    if streamed.length != len(document):
        raise SystemExit(f"{args.kv_dir} holds {streamed.length} tokens, not {len(document)}")
    streamed.cache.release_gpu()
    torch.cuda.empty_cache()
    stage = LayerStage(length=streamed.length, gpu_tokens=args.stage_gpu_slots, kv_dtype="fp8", device=rt.device)
    staged_seconds = []

    def stage_layer(layer: int):
        t = time.perf_counter()
        stage.fill(streamed.cache.files, layer, streamed.length)
        staged_seconds.append(time.perf_counter() - t)
        return stage

    t = time.perf_counter()
    masses = locate_many(streamed, requests, stage_layer=stage_layer)
    torch.cuda.synchronize()
    batched_seconds = time.perf_counter() - t
    report = {"tokens": len(document), "stage_gpu_slots": args.stage_gpu_slots, "requests": []}
    ok = True
    for request, (ref_mass, ref_seconds), mass in zip(requests, reference, masses):
        same = bool(torch.equal(ref_mass, mass.cpu()))
        ok &= same
        diff = float((ref_mass - mass.cpu()).abs().max())
        report["requests"].append({
            "tokens": len(request.query_ids), "reduce": request.reduce, "score_tokens": request.score_tokens,
            "identical": same, "max_abs_diff": diff, "reference_seconds": round(ref_seconds, 1),
            "batched_seconds": round(request.seconds, 1),
            "top5_ref": torch.topk(ref_mass, 5).indices.tolist(), "top5_batched": torch.topk(mass.cpu(), 5).indices.tolist(),
        })
    report["batched_total_seconds"] = round(batched_seconds, 1)
    report["staging_seconds"] = round(sum(staged_seconds), 1)
    report["stage_read_seconds"] = round(stage.read_seconds, 1)
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    streamed.close()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
