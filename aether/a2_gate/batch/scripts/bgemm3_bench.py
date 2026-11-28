"""``batch_kernels.GemmPlan`` (pipelined, multi-matrix, split-K W4A16 GEMM) on the A2: correctness and speed.

Checks single and fused plans, with and without split-K and accumulation, against the prefill dequant
kernels' fp16 weights; then times one decode step's matrices grouped as the batched engine will launch
them (gate+up together, the delta-net's qkv+gate together, attention q+k+v together).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bgemm_bench import random_raw, timeit  # noqa: E402

from deepinfer.qwen35 import batch_kernels as BK  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402

Q4, Q6 = K.GGML_Q4_K, K.GGML_Q6_K
# launch groups of one decode step: (name, [(rows, cols, qtype)], count)
GROUPS = [
    ("gate+up", [(12288, 4096, Q4), (12288, 4096, Q4)], 32),
    ("ffn_down", [(4096, 12288, Q4)], 32),
    ("gdn qkv+z", [(8192, 4096, Q4), (4096, 4096, Q4)], 24),
    ("ssm_out", [(4096, 4096, Q4)], 24),
    ("attn q+k+v", [(8192, 4096, Q4), (1024, 4096, Q4), (1024, 4096, Q4)], 8),
    ("attn_output", [(4096, 4096, Q4)], 8),
    ("head", [(248320, 4096, Q6)], 1),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", default="32,48,64")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    report = {"checks": [], "step_ms": {}, "times": []}
    ok = True
    for qtype in (Q4, Q6):
        mats = [K.QTensor.from_raw(qtype, r, 1024, random_raw(qtype, r, 1024, rng)) for r in (300, 128, 4096)]
        refs = [m.dequant(dtype=torch.float16).float() for m in mats]
        for T in (1, 9, 48, 64):
            x = torch.randn(T, 1024, device="cuda") * 0.5
            xp = torch.empty(T, 1024, dtype=torch.float16, device="cuda")
            BK.to_xp(x, xp, T)
            for splits in (1, 2, 4):
                outs = [torch.randn(T, m.rows, device="cuda") for m in mats]
                base = [o.clone() for o in outs]
                plan = BK.GemmPlan([(mats[0], outs[0], True), (mats[1], outs[1], False), (mats[2], outs[2], True)],
                                   "cuda", splits=splits)
                plan(xp, T)
                for i, (m, ref) in enumerate(zip(mats, refs)):
                    want = x.half().float() @ ref.t() + (base[i] if i != 1 else 0)
                    err = float((outs[i] - want).abs().max() / want.abs().max())
                    ok &= err < 2e-3
                    report["checks"].append({"qtype": qtype, "T": T, "splits": splits, "seg": i, "err": err})
                print(f"check q{qtype} T {T:>2} splits {splits}: errs "
                      + " ".join(f"{c['err']:.1e}" for c in report["checks"][-3:]), flush=True)
    print("CHECKS", "PASS" if ok else "FAIL", flush=True)
    groups = []
    for name, shapes, count in GROUPS:
        mats = [K.QTensor.from_raw(q, r, c, random_raw(q, r, c, rng)) for r, c, q in shapes]
        groups.append((name, mats, count))
    for T in (int(t) for t in args.tokens.split(",")):
        step = 0.0
        for name, mats, count in groups:
            xp = (torch.randn(T, mats[0].cols, device="cuda") * 0.5).half()
            outs = [torch.zeros(64, m.rows, device="cuda") for m in mats]
            plan = BK.GemmPlan([(m, o, False) for m, o in zip(mats, outs)], "cuda")
            seconds = timeit(lambda: plan(xp, T))
            macs = sum(m.rows * m.cols for m in mats) * T
            print(f"T {T:>2} {name:<12} {seconds * 1e3:7.3f} ms  {2 * macs / seconds / 1e12:5.2f} TFLOPS  "
                  f"splits {plan.splits} units {plan.units}  x{count}", flush=True)
            report["times"].append({"group": name, "T": T, "ms": round(seconds * 1e3, 3), "splits": plan.splits})
            step += seconds * count
        report["step_ms"][T] = round(step * 1e3, 1)
        print(f"T {T:>2}: matrices of one decode step {step * 1e3:.1f} ms -> {T / step:.0f} tok/s (matrices only)",
              flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
