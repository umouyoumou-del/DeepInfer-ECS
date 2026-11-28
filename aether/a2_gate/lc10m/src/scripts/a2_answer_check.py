"""Threaded, batched answering vs ``needle_complex.answer_questions`` run as written: same records.

The 10M run answers its questions in threads under ``BatchedScorer``: locates wait for a
shared pass over staged layers, the neutral baseline rides along in the first pass, and
everything else is ``needle_complex.answer_questions`` itself.  This runs a few questions of
the 39-needle suite both ways on one short document:

1. reference - an all-VRAM ``DeepSeekLongContext``, ``answer_questions`` over the questions
   one after another, exactly as ``needle_complex.py`` does;
2. batched - the same document prefilled through ``StreamingLongContext`` into layer files,
   answered by ``BatchedScorer`` with one thread per question, layers staged per pass by
   ``DiskStager`` exactly as the 10M run does (page-cache prefetch of the next layer, buffered
   fill), with a VRAM budget small enough that most of each layer sits in pinned RAM.

Every result record (answer text, hits, located needles, rounds, and each round's blocks,
lines and answer) must be identical.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import needle_complex  # noqa: E402
from needle_longctx import MODELS  # noqa: E402

from deepinfer.longctx_suite import NEUTRAL_PROMPT, build_document, build_suite, document_hash  # noqa: E402
from deepinfer.moe.deepseek_longctx import DeepSeekLongContext  # noqa: E402
from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime  # noqa: E402
from deepinfer.moe.latent_batch import LAZY, BatchedScorer, DiskStager  # noqa: E402
from deepinfer.moe.latent_mla import DualChunkPositions  # noqa: E402
from deepinfer.moe.streaming_longctx import StreamingLongContext  # noqa: E402

COMPARED = ("answer", "hits", "extras", "forbidden", "full", "located", "rounds", "reread_tokens", "variant_answers")


def strip(record: dict) -> dict:
    out = {key: record.get(key) for key in COMPARED}
    out["trace"] = [
        {key: step.get(key) for key in ("round", "new_blocks", "final_blocks", "lines", "line_positions", "answer",
                                         "query_tokens", "answer_tokens")}
        for step in (record.get("trace") or [])
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--haystack-root", default=os.path.dirname(os.__file__))
    parser.add_argument("--tokens", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--encode-window", type=int, default=16384)
    parser.add_argument("--questions", default="0,18", help="indices into the 21-question suite")
    parser.add_argument("--kv-dir", required=True)
    parser.add_argument("--stage-vram-mib", type=int, default=160, help="VRAM for a staged layer (the rest is pinned)")
    parser.add_argument("--max-new", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--locate-warps", type=int, default=4, help="num_warps of the batched side's locate kernel")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    gguf, meta, trained = MODELS["coder"]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(args.meta_root, meta), trust_remote_code=True)
    needles, questions = build_suite(args.seed)
    picked = [questions[int(i)] for i in args.questions.split(",")]
    document = build_document(tok, args.tokens, needles, args.haystack_root)
    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta), device="cuda:0", verbose=False,
    )
    rt.expert_store.clear_gpu_cache()
    rt.expert_store.set_gpu_cache_active(False)
    positions = DualChunkPositions(trained, trained * 3 // 4, -1)
    answer_args = SimpleNamespace(
        score="max-contrast", mode="feedback", refine=12, order="document", top=32, follow_top=8,
        neighbors=1, rounds=args.rounds, max_new=args.max_new, near_window=98304, follow_final=32,
        final_with_question=False, final_entity_rows=False, check_copies=False, self_check=False, value_pick=False,
    )
    report: dict = {"tokens": len(document), "document_sha256": document_hash(document),
                    "questions": [q["question"] for q in picked]}

    # 1. reference
    session = DeepSeekLongContext(
        rt, capacity=len(document) + 2048, kv_dtype="fp8", positions=positions, encode_window=args.encode_window,
    )
    t = time.perf_counter()
    session.prefill(document)
    torch.cuda.synchronize()
    report["reference_prefill_seconds"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    reference, _ = needle_complex.answer_questions(session, tok, picked, needles, answer_args)
    report["reference_answer_seconds"] = round(time.perf_counter() - t, 1)
    del session
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # 2. batched
    shutil.rmtree(args.kv_dir, ignore_errors=True)
    streamed = StreamingLongContext(
        rt, capacity=len(document) + 2048, directory=args.kv_dir, kv_dtype="fp8", positions=positions,
        encode_window=args.encode_window, meta={"check": "answer"},
    )
    t = time.perf_counter()
    streamed.prefill(document)
    torch.cuda.synchronize()
    report["stream_prefill_seconds"] = round(time.perf_counter() - t, 1)
    streamed.cache.release_gpu()
    torch.cuda.empty_cache()
    stager = DiskStager(
        streamed.cache.files, streamed.length, device=rt.device,
        vram_bytes=args.stage_vram_mib << 20, temps_bytes=64 << 20, prefetch=True, log=print,
    )
    scorer = BatchedScorer(
        streamed, stager=stager, memo_dir=os.path.join(args.kv_dir, "locate_memo"),
        salt=f"{report['document_sha256']}:{streamed.length}",
        baseline_ids=tok.encode(NEUTRAL_PROMPT, add_special_tokens=False), baseline_reduce="max",
        locate_options={"num_warps": args.locate_warps},
    )

    def worker(question):
        def run():
            results, _ = needle_complex.answer_questions(streamed, tok, [question], needles, answer_args, baseline=LAZY)
            return results[0]

        return run

    t = time.perf_counter()
    batched = scorer.run([worker(q) for q in picked])
    report["batched_answer_seconds"] = round(time.perf_counter() - t, 1)
    report["passes"] = scorer.passes
    report["stages"] = stager.passes
    streamed.close()

    same = []
    for ref, got in zip(reference, batched):
        a, b = strip(ref), strip(got)
        same.append(a == b)
        if a != b:
            report.setdefault("differences", []).append(
                {key: [a[key], b[key]] for key in a if a[key] != b[key]}
            )
    report["identical"] = same
    report["reference"] = [strip(r) for r in reference]
    print(json.dumps({k: v for k, v in report.items() if k != "reference"}, indent=1, ensure_ascii=False)[:6000], flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, ensure_ascii=False)
    print("RESULT", "PASS" if all(same) else "FAIL", flush=True)
    raise SystemExit(0 if all(same) else 1)


if __name__ == "__main__":
    main()
