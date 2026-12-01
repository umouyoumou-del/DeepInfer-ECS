"""End-to-end 10M-context real GPU LLM inference verification script.

Builds (or reuses) a 10M+ token corpus with a persistent SQLite WAL FTS5 index,
loads DeepSeek-Coder-V2-Lite-Instruct GGUF onto CUDA via DeepSeekV2LiteGGUFRuntime,
and executes real open-ended GPU LLM inference + structured fast-path + LRU cache
queries through HierarchicalChat.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any


def build_10m_corpus_and_index(
    tokenizer: Any,
    corpus_path: Path,
    index_path: Path,
    target_tokens: int = 10_000_000,
) -> int:
    from deepinfer.retrieval.hybrid import chunk_text

    stdlib = Path(os.path.dirname(os.__file__))
    parts = [p.read_text(encoding="utf-8", errors="ignore") for p in sorted(stdlib.glob("*.py"))[:80]]
    base = "\n".join(parts)
    base_toks = len(tokenizer.encode(base, add_special_tokens=False))
    reps = max(1, (target_tokens // max(1, base_toks)) + 1)

    n1 = "\n# ARCH_NOTE_ALPHA: The Helios-9 telemetry collector binds on UDP port 47812 using CBOR framing and rotates keys every 18 hours.\n"
    n2 = "\n# ARCH_NOTE_OMEGA: In module aurora_scheduler.py, the default preemption_grace_ms constant is set to 4250 milliseconds for A2 nodes.\n"
    n3 = "\nThe special magic number for emerald lynx is: 8392041.\n"

    full_parts = []
    for i in range(reps):
        extra = n1 if i == reps // 10 else (n3 if i == reps // 2 else (n2 if i == int(reps * 0.9) else ""))
        full_parts.append(base + extra)
    full_text = "\n".join(full_parts)
    est_tokens = base_toks * reps + 120

    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_path.write_text(full_text, encoding="utf-8")

    index_path.unlink(missing_ok=True)
    con = sqlite3.connect(index_path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA cache_size=-65536")
    con.execute("CREATE VIRTUAL TABLE chunks USING fts5(body, cid UNINDEXED)")
    con.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    chunks = chunk_text(full_text, 2000)
    con.executemany("INSERT INTO chunks(cid, body) VALUES (?,?)", list(enumerate(chunks)))
    con.execute("INSERT INTO meta(key,value) VALUES ('tokens',?)", (str(est_tokens),))
    con.execute("INSERT INTO meta(key,value) VALUES ('chunks',?)", (str(len(chunks)),))
    con.commit()
    con.close()
    return est_tokens


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepInfer-ECS 10M 上下文端到端真实大模型推理验证")
    parser.add_argument("-m", "--model", required=True, help="DeepSeek-Coder-V2-Lite GGUF path")
    parser.add_argument("--meta", required=True, help="Tokenizer/config meta directory")
    parser.add_argument("--corpus", default="/opt/diq/lc/tenm_prod_corpus.txt")
    parser.add_argument("--index", default="/opt/diq/lc/tenm_prod_fts.sqlite")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--target-tokens", type=int, default=10_000_000)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer

    from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime
    from deepinfer.moe.hierarchical_service import HierarchicalChat

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.meta, trust_remote_code=True)
    corpus_path = Path(args.corpus)
    index_path = Path(args.index)
    if args.rebuild_index or not corpus_path.exists() or not index_path.exists():
        build_10m_corpus_and_index(tok, corpus_path, index_path, target_tokens=args.target_tokens)

    rt = DeepSeekV2LiteGGUFRuntime(args.model, meta_dir=args.meta, device="cuda", verbose=False)
    t_load = time.time() - t0

    t1 = time.time()
    chat = HierarchicalChat(
        rt, tok,
        text_path=corpus_path,
        index_path=index_path,
        capacity=max(12_000_000, args.target_tokens + 1_000_000),
        top_k=args.top_k,
        max_new=args.max_new,
    )
    t_warm = time.time() - t1

    questions = [
        "In ARCH_NOTE_ALPHA, what UDP port and framing format does the Helios-9 telemetry collector use, and how often does it rotate keys? Answer briefly.",
        "In ARCH_NOTE_OMEGA for aurora_scheduler.py, what is the default preemption_grace_ms value for A2 nodes? Answer briefly.",
        "What is the special magic number for emerald lynx?",
        "What is the special magic number for emerald lynx?",
    ]

    results = []
    try:
        for q in questions:
            evs = chat.ask(q)
            while True:
                ev = evs.get(timeout=120)
                if ev.get("event") in ("done", "error"):
                    results.append({
                        k: ev.get(k)
                        for k in (
                            "event", "question", "final", "answer", "seconds",
                            "first_token", "tokens", "read_tokens", "retrieval_ms", "cache_hit", "message",
                        )
                    })
                    break
        payload = {
            "gpu": torch.cuda.get_device_name(0),
            "vram_alloc_gib": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "model_load_s": round(t_load, 2),
            "warm_start_10m_s": round(t_warm, 2),
            "context_tokens": chat.status()["context"],
            "answers": results,
            "metrics": chat.metrics_snapshot(),
        }
    finally:
        chat.close()

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
