"""Where one batched decode step's time goes on the A2: CUDA-event timing of every launch, by kernel."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from batch_bench import prompts  # noqa: E402

from deepinfer.qwen35 import batch_kernels as BK  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402
from deepinfer.qwen35.batch import BatchDecoder  # noqa: E402
from deepinfer.qwen35.fast import FastQwen35  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", default="/opt/diq/models/Nyx-RP-9B-Instruct-2608-v1.Q4_K_M.gguf")
    parser.add_argument("--meta", default="/opt/diq/meta/nyx-rp-9b")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    fast = FastQwen35(args.gguf, max_ctx=512, enable_draft=False, kv_cache="f16", embed_on_host=True, verbose=False)
    ps = prompts(tok, args.batch)
    dec = BatchDecoder(fast, args.batch, max(len(p) for p in ps) + 160, graphs=False)
    for i, p in enumerate(ps):
        dec.load(i, p)
    for _ in range(3):                      # warm up (kernel compile, allocator)
        dec.step()
    torch.cuda.synchronize()
    events = []
    orig_b, orig_k = BK.launch, K.launch

    def timed(orig):
        def run(name, *a, **kw):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            orig(name, *a, **kw)
            e.record()
            events.append((name, s, e))
        return run

    BK.launch, K.launch = timed(orig_b), timed(orig_k)
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    dec._issue_step()
    t1.record()
    torch.cuda.synchronize()
    BK.launch, K.launch = orig_b, orig_k
    total = t0.elapsed_time(t1)
    by = defaultdict(lambda: [0.0, 0])
    for name, s, e in events:
        key = name.split("_n")[0] if name.startswith("bgemm") else name
        by[key][0] += s.elapsed_time(e)
        by[key][1] += 1
    rows = sorted(by.items(), key=lambda kv: -kv[1][0])
    print(f"step (eager, B={args.batch}): {total:.1f} ms; sum of kernels {sum(v[0] for v in by.values()):.1f} ms")
    for name, (ms, n) in rows:
        print(f"  {name:<18} {ms:8.2f} ms  {n:4d} launches  {100 * ms / total:5.1f}%")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"batch": args.batch, "step_ms": total, "kernels": {k: v for k, v in rows}}, handle, indent=1)


if __name__ == "__main__":
    main()
