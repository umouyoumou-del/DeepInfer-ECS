"""v4 GEMM (``GemmPlan4``: one barrier per step, precomputed loads) vs v3 on the A2: bit-identical outputs, speed."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bgemm3_bench import GROUPS  # noqa: E402
from bgemm_bench import random_raw, timeit  # noqa: E402

from deepinfer.qwen35 import batch_kernels as BK  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402

Q4, Q6 = K.GGML_Q4_K, K.GGML_Q6_K


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="64")
    parser.add_argument("--new", default="GemmPlan4")
    parser.add_argument("--old", default="GemmPlan3")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    new_cls, old_cls = getattr(BK, args.new), getattr(BK, args.old)
    rng = np.random.default_rng(5)
    report = {"checks": [], "times": []}
    ok = True
    for qtype in (Q4, Q6):
        mats = [K.QTensor.from_raw(qtype, r, 1024, random_raw(qtype, r, 1024, rng)) for r in (300, 256, 4096)]
        for T in (1, 9, 48, 64):
            x = torch.randn(T, 1024, device="cuda") * 0.5
            xp = torch.empty(T, 1024, dtype=torch.float16, device="cuda")
            BK.to_xp2(x, xp, T)
            for splits in (1, 2, 4):
                start = [torch.randn(T, m.rows, device="cuda") for m in mats]
                res = []
                for cls in (old_cls, new_cls):
                    outs = [s.clone() for s in start]
                    plan = cls([(mats[0], outs[0], True), (mats[1], outs[1], False), (mats[2], outs[2], True)],
                               "cuda", splits=splits)
                    plan(xp, T)
                    res.append(outs)
                same = all(torch.equal(a, b) for a, b in zip(*res))
                ok &= same
                report["checks"].append({"qtype": qtype, "T": T, "splits": splits, "identical": same})
                if not same:
                    print(f"DIFF q{qtype} T {T} splits {splits}", flush=True)
    print("IDENTICAL", "PASS" if ok else "FAIL", flush=True)
    groups = []
    for name, shapes, count in GROUPS:
        groups.append((name, [K.QTensor.from_raw(q, r, c, random_raw(q, r, c, rng)) for r, c, q in shapes], count))
    for T in (int(t) for t in args.tokens.split(",")):
        step = {"old": 0.0, "new": 0.0}
        for name, mats, count in groups:
            xp = (torch.randn(T, mats[0].cols, device="cuda") * 0.5).half()
            outs = [torch.zeros(64, m.rows, device="cuda") for m in mats]
            row = {}
            for tag, cls in (("old", old_cls), ("new", new_cls)):
                plan = cls([(m, o, False) for m, o in zip(mats, outs)], "cuda")
                seconds = timeit(lambda: plan(xp, T), repeats=7)
                step[tag] += seconds * count
                row[tag] = (seconds, plan.splits, plan.units)
            macs = sum(m.rows * m.cols for m in mats) * T
            print(f"T {T:>2} {name:<12} old {row['old'][0] * 1e3:7.3f} ms  new {row['new'][0] * 1e3:7.3f} ms "
                  f"({2 * macs / row['new'][0] / 1e12:5.2f} TFLOPS, splits {row['new'][1]}, units {row['new'][2]})  "
                  f"x{count}", flush=True)
            report["times"].append({"group": name, "T": T, "old_ms": round(row["old"][0] * 1e3, 3),
                                    "new_ms": round(row["new"][0] * 1e3, 3)})
        print(f"T {T:>2}: one step's matrices old {step['old'] * 1e3:.1f} ms, new {step['new'] * 1e3:.1f} ms -> "
              f"{T / step['new']:.0f} tok/s (matrices only)", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
