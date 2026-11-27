"""Per-kernel time of one fast-path decode step (run under nsys).

    nsys profile -t cuda --cuda-graph-trace=node -o /tmp/q35 python scripts/prof_qwen35_step.py MODEL.gguf
    nsys stats -r cuda_gpu_kern_sum /tmp/q35.nsys-rep
"""

from __future__ import annotations

import argparse

import torch

from deepinfer.qwen35.fast import FastQwen35


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--pos", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--mtp", action="store_true", help="profile the speculative (MTP) step")
    args = ap.parse_args()
    rt = FastQwen35(args.model, max_ctx=args.ctx, verbose=False)
    rt.capture()
    rt.sampler.set(0.0, 1, 1.0, 0.0, 1)
    dt = rt.bench_decode(args.steps, pos=args.pos, speculative=args.mtp)
    torch.cuda.synchronize()
    print(f"graph step {dt * 1000:.2f} ms at pos {args.pos} ({'mtp' if args.mtp else 'plain'})")
    from collections import defaultdict

    from deepinfer.qwen35 import kernels as K

    totals = defaultdict(float)
    counts = defaultdict(int)
    for _ in range(3):
        rt._set_ctl(0, args.pos)
        K.PROFILE = []
        if args.mtp:
            rt._issue_mtp_step()
        else:
            rt._issue_step(1)
        torch.cuda.synchronize()
        for name, a, b in K.PROFILE:
            label = name
            totals[label] += a.elapsed_time(b) / 3
            counts[label] += 1
        K.PROFILE = None
    tot = sum(totals.values())
    print(f"eager kernel time {tot:.2f} ms ({sum(counts.values()) // 3} launches)")
    sizes = {}
    for plan in (rt.mtp_plans or ()):
        sizes[plan.tag] = sum(qt.nbytes for qt, _, _ in plan.items)
    for plans in rt.plans.values():
        for group in plans[0]:
            for plan in group:
                sizes[plan.tag] = sum(qt.nbytes for qt, _, _ in plan.items)
        sizes[plans[1].tag] = sum(qt.nbytes for qt, _, _ in plans[1].items)
    for name, ms in sorted(totals.items(), key=lambda kv: -kv[1]):
        n = counts[name] // 3
        gbs = f"{sizes[name] * n / (ms / 1000) / 1e9:6.1f} GB/s" if name in sizes else ""
        print(f"  {ms:7.3f} ms {ms / tot * 100:5.1f}%  {n:4d} x {ms / n * 1000:8.1f} us  {gbs:>11}  {name}")


if __name__ == "__main__":
    main()
