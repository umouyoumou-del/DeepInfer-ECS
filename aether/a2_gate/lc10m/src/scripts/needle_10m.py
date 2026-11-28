"""The 39-needle suite at 10,000,000 tokens on one small GPU, with the KV streamed to disk.

Same document, questions, answering method and scoring as ``scripts/needle_complex.py``
(locate over every cached slot with the model's own attention, re-read, short-context
answer; ``answer_questions`` is called as is), with three changes that a 15 GiB card,
19.5 GiB of RAM and a 34-80 MB/s disk force:

* **prefill** goes through :class:`~deepinfer.moe.streaming_longctx.StreamingLongContext`:
  the sink and a ring of recent slots on the GPU, every block appended to one file per
  layer with O_DIRECT (165 GiB at 10M), a checkpoint every few blocks - ``--phase prefill``
  can be stopped and started again;
* **locate** reads the whole cache, so the questions run in threads under
  :class:`~deepinfer.moe.latent_batch.BatchedScorer`: when every question waits for a locate,
  one pass stages each layer once (part in VRAM, the rest in pinned RAM) and runs all of
  them through it.  Every pass's masses are memoized, so ``--phase answer`` resumes too;
* the experts live in the expert store's host cache (``--expert-cache-mb``): read from the
  GGUF each time they would come off the disk.

``--yield`` pauses between layers whenever another process on the GPU is busy (the box also
serves an API).

    python scripts/needle_10m.py --phase prefill --tokens 10000000 --kv-dir /root/di_work/lc10m/kv10m
    python scripts/needle_10m.py --phase answer  --tokens 10000000 --kv-dir /root/di_work/lc10m/kv10m --out ...
"""

from __future__ import annotations

import argparse
import json
import os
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
from deepinfer.moe import deepseek_longctx, latent_locate  # noqa: E402
from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime  # noqa: E402
from deepinfer.moe.latent_batch import LAZY, BatchedScorer, DiskStager  # noqa: E402
from deepinfer.moe.latent_mla import DualChunkPositions  # noqa: E402
from deepinfer.moe.latent_stream import GpuYield  # noqa: E402
from deepinfer.moe.streaming_longctx import StreamingLongContext  # noqa: E402

_GIB = 2**30


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def ram(tag: str = "") -> str:
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            rss = next(int(line.split()[1]) for line in handle if line.startswith("VmRSS"))
        with open("/proc/meminfo", encoding="ascii") as handle:
            avail = next(int(line.split()[1]) for line in handle if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return ""
    free, total = torch.cuda.mem_get_info()
    return (f"{tag}rss {rss / 2**20:.1f} GiB, RAM available {avail / 2**20:.1f} GiB, "
            f"VRAM free {free / _GIB:.2f} GiB")


def yield_everywhere(yielder: GpuYield | None):
    """Yield points before every layer-sized GPU step the answering code takes."""

    if yielder is None:
        return lambda: None
    patched = [
        (deepseek_longctx, "prefill_attention"), (deepseek_longctx, "moe_prefill"),
        (deepseek_longctx, "decode_attention"), (latent_locate, "_partial"),
    ]
    originals = [(module, name, getattr(module, name)) for module, name in patched]

    def wrap(function):
        def wrapped(*args, **kwargs):
            yielder.point()
            return function(*args, **kwargs)

        return wrapped

    for module, name, function in originals:
        setattr(module, name, wrap(function))

    def undo() -> None:
        for module, name, function in originals:
            setattr(module, name, function)

    return undo


def warm_file(path: str, piece: int = 32 << 20) -> float:
    """Read a file through the page cache (the model's experts are served from there)."""

    began = time.perf_counter()
    scratch = bytearray(piece)
    view = memoryview(scratch)
    with open(path, "rb", buffering=0) as handle:
        while handle.readinto(view):
            pass
    return time.perf_counter() - began


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase", choices=("prefill", "answer", "all"), default="all")
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--haystack-root", default=os.path.dirname(os.__file__))
    parser.add_argument("--tokens", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--kv-dir", required=True)
    parser.add_argument("--encode-window", type=int, default=16384)
    parser.add_argument("--expert-cache-mb", type=int, default=0, help="0: experts come from the page cache (no second copy in RAM)")
    parser.add_argument("--vram-reserve-gib", type=float, default=0.6,
                        help="VRAM left free for the other processes on the card while a layer is staged")
    parser.add_argument("--no-prefetch", action="store_true", help="read each layer only when it is staged")
    parser.add_argument("--locate-warps", type=int, default=4,
                        help="num_warps of the locate kernel (4: 1.4-1.5x faster than 8 on the A2, same bits)")
    parser.add_argument("--yield", dest="yield_gpu", action="store_true", help="pause while other GPU processes are busy")
    parser.add_argument("--kinds", default="MK,MV,MQ,VT,2H")
    parser.add_argument("--limit", type=int, default=0, help="ask at most N questions, round-robin over the kinds")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=1024)
    parser.add_argument("--near-window", type=int, default=98304)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    gguf, meta, trained = MODELS["coder"]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(args.meta_root, meta), trust_remote_code=True)
    needles, questions = build_suite(args.seed)
    kinds = set(args.kinds.split(","))
    questions = [q for q in questions if q["kind"] in kinds]
    if args.limit and len(questions) > args.limit:
        by_kind: dict[str, list[dict]] = {}
        for question in questions:
            by_kind.setdefault(question["kind"], []).append(question)
        picked: list[dict] = []
        while len(picked) < args.limit and any(by_kind.values()):
            for kind in list(by_kind):
                if by_kind[kind] and len(picked) < args.limit:
                    picked.append(by_kind[kind].pop(0))
        questions = picked
    started = time.perf_counter()
    document = build_document(tok, args.tokens, needles, args.haystack_root)
    sha = document_hash(document)
    log(f"document {len(document):,} tokens, sha256 {sha[:16]}, {len(needles)} needles "
        f"({time.perf_counter() - started:.0f} s); {len(questions)} questions")

    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta),
        device="cuda:0", verbose=False, expert_cache_mb=args.expert_cache_mb,
    )
    if rt.expert_store is not None:  # one fixed expert path: always the host cache, never VRAM
        rt.expert_store.clear_gpu_cache()
        rt.expert_store.set_gpu_cache_active(False)
        torch.cuda.empty_cache()
    log("runtime loaded; " + ram())
    yielder = GpuYield() if args.yield_gpu else None
    if yielder is not None:
        log(f"yielding to GPU processes {yielder.pids}")
    positions = DualChunkPositions(trained, trained * 3 // 4, -1)
    built = {"model": "coder", "document_sha256": sha, "tokens": len(document), "seed": args.seed,
             "encode_window": args.encode_window, "trained": positions.trained, "chunk": positions.chunk}
    capacity = len(document) + 2048
    state = StreamingLongContext.read_state(args.kv_dir)
    if state is not None:
        if state.get("meta") != built:
            raise SystemExit(f"{args.kv_dir} holds a different document or settings: {state.get('meta')}")
        session = StreamingLongContext.resume(rt, args.kv_dir, yielder=yielder)
        log(f"resumed at {session.length:,} of {len(document):,} tokens")
    else:
        session = StreamingLongContext(
            rt, capacity=capacity, directory=args.kv_dir, kv_dtype="fp8", positions=positions,
            encode_window=args.encode_window, meta=built, yielder=yielder,
        )
        log(f"new streamed cache in {args.kv_dir}: {session.cache.disk_bytes() / _GIB:.1f} GiB of layer files, "
            f"ring {session.cache.ring:,} slots ({session.cache.gpu_bytes() / _GIB:.2f} GiB VRAM)")
    report: dict = {"tokens": len(document), "document_sha256": sha, "seed": args.seed,
                    "encode_window": args.encode_window, "kv": "fp8", "positions": "dca", "trained": trained}

    # ---------------------------------------------------------------- prefill
    if session.length < len(document) and args.phase in ("prefill", "all"):
        first = session.length
        began = time.perf_counter()
        last = [began]

        def progress(done: int, total: int, elapsed: float) -> None:
            now = time.perf_counter()
            if now - last[0] >= 300 or done == total:
                last[0] = now
                rate = done / max(elapsed, 1e-9)
                left = (total - done) / max(rate, 1e-9)
                paused = yielder.paused if yielder is not None else 0.0
                log(f"prefill {first + done:,}/{len(document):,} tokens, {rate:.0f} tok/s, "
                    f"{elapsed / 3600:.2f} h this run, ~{left / 3600:.1f} h left; "
                    f"writer {session.cache.write_seconds / 60:.1f} min busy, "
                    f"{session.cache.wait_seconds:.0f} s waited; paused {paused / 60:.1f} min; " + ram())

        session.prefill(document[first:], progress=progress)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        report["prefill_seconds_this_run"] = round(seconds, 1)
        log(f"prefill done: {session.length:,} tokens; this run {seconds / 3600:.2f} h, all runs "
            f"{session.prefill_seconds / 3600:.2f} h of which {session.paused_seconds / 60:.1f} min paused")
    if session.length < len(document):
        log(f"cache holds {session.length:,} of {len(document):,} tokens; stopping (phase {args.phase})")
        session.close()
        return
    if args.phase == "prefill":
        session.close()
        return

    # ---------------------------------------------------------------- answer
    report["prefill_seconds"] = round(session.prefill_seconds, 1)
    report["prefill_paused_seconds"] = round(session.paused_seconds, 1)
    session.cache.flush()
    files = session.cache.files
    session.cache.release_gpu()
    torch.cuda.empty_cache()
    model_file = os.path.join(args.models_dir, gguf)
    log(f"model file back in the page cache in {warm_file(model_file):.0f} s; " + ram())
    vram = torch.cuda.mem_get_info()[0] - int(args.vram_reserve_gib * _GIB)

    def rewarm() -> None:
        log(f"  model file re-read into the page cache in {warm_file(model_file):.0f} s")

    stager = DiskStager(
        files, session.length, device=rt.device, vram_bytes=vram, prefetch=not args.no_prefetch,
        after_pass=None if args.no_prefetch else rewarm, log=log,
    )

    answer_args = SimpleNamespace(
        score="max-contrast", mode="feedback", refine=12, order="document", top=32, follow_top=8,
        neighbors=1, rounds=args.rounds, max_new=args.max_new, near_window=args.near_window,
        follow_final=32, final_with_question=False, final_entity_rows=False,
        check_copies=False, self_check=False, value_pick=False,
    )
    scorer = BatchedScorer(
        session, stager=stager, memo_dir=os.path.join(args.kv_dir, "locate_memo"),
        salt=f"{sha}:{session.length}:{args.encode_window}",
        baseline_ids=tok.encode(NEUTRAL_PROMPT, add_special_tokens=False), baseline_reduce="max",
        point=None if yielder is None else yielder.point, log=log,
        locate_options={"num_warps": args.locate_warps},
    )
    undo = yield_everywhere(yielder)
    finished: dict[int, float] = {}
    began = time.perf_counter()

    def worker(number: int, question: dict):
        def run():
            try:
                results, _ = needle_complex.answer_questions(
                    session, tok, [question], needles, answer_args, baseline=LAZY,
                )
            except Exception as error:  # noqa: BLE001 - one failed question must not lose the others
                import traceback

                log(f"question {number + 1} failed: {error!r}\n{traceback.format_exc()}")
                return {"mode": "feedback", "kind": question["kind"], "question": question["question"],
                        "expected": question["expected"], "answer": "", "hits": [], "extras": [], "forbidden": [],
                        "full": False, "located": [False] * len(question["needles"]), "rounds": None,
                        "error": repr(error)}
            finished[number] = time.perf_counter() - began
            record = results[0]
            log(f"question {number + 1:>2} {record['kind']:<2} {'FULL' if record['full'] else 'MISS'} "
                f"{len(record['hits'])}/{len(record['expected'])} located {sum(record['located'])}/{len(record['located'])} "
                f"rounds {record['rounds']} | {record['answer'][-90:]!r}")
            return record

        return run

    try:
        results = scorer.run([worker(number, question) for number, question in enumerate(questions)])
    finally:
        undo()
    seconds = time.perf_counter() - began
    rows = list(results)
    summary = {
        "feedback": {
            "questions_full": f"{sum(r['full'] for r in rows)}/{len(rows)}",
            "items": f"{sum(len(r['hits']) for r in rows)}/{sum(len(r['expected']) for r in rows)}",
            "by_kind": {
                kind: f"{sum(r['full'] for r in rows if r['kind'] == kind)}/{sum(1 for r in rows if r['kind'] == kind)}"
                for kind in dict.fromkeys(r["kind"] for r in rows)
            },
        }
    }
    log(f"answered {len(rows)} questions in {seconds / 3600:.2f} h: {summary['feedback']}")
    report.update({
        "answer_seconds": round(seconds, 1), "passes": scorer.passes, "memo_hits": scorer.memo_hits,
        "stages": stager.passes,
        "paused_seconds": None if yielder is None else round(yielder.paused, 1),
        "settings": vars(answer_args), "summary": summary, "needles": needles, "results": rows,
    })
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, ensure_ascii=False)
        log(f"wrote {args.out}")
    session.close()


if __name__ == "__main__":
    main()
