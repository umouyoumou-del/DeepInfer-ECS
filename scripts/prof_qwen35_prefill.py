"""Kernel-level profile of the fast Qwen3.5 prefill (torch.profiler, CUPTI sees CuPy kernels too).

    python scripts/prof_qwen35_prefill.py MODEL.gguf --n 2048
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.profiler import ProfilerActivity, profile

from deepinfer.qwen35.fast import FastQwen35


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--rows", type=int, default=25)
    args = ap.parse_args()
    rt = FastQwen35(args.model, max_ctx=8192, verbose=False)
    rt.capture()
    rt.sampler.set(0.0, 1, 1.0, 0.0, 1)
    ids = torch.randint(1000, 150000, (args.n,), generator=torch.Generator().manual_seed(0)).tolist()
    rt.prefill(ids, mtp=not args.no_mtp)          # warm-up
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        rt.prefill(ids, mtp=not args.no_mtp)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    print(f"prefill {args.n} tok: {dt * 1000:.1f} ms ({args.n / dt:.1f} tok/s)")
    events = prof.key_averages()
    cuda_total = sum(e.self_device_time_total for e in events) / 1000
    print(f"total GPU kernel time {cuda_total:.1f} ms")
    print(events.table(sort_by="self_device_time_total", row_limit=args.rows, max_name_column_width=60))


if __name__ == "__main__":
    main()
