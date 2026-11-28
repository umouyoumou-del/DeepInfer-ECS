"""v3 GEMM (``GemmPlan3``: lop3 dequant, 8-warp Q4R tiles, XP2 activations) vs v2 on the A2."""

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
    parser.add_argument("--tokens", default="32,48,64")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rng = np.random.default_rng(2)
    report = {"checks": [], "step_ms": {}, "times": []}
    ok = True
    order = BK.xp2_order(1024, "cuda")
    x = torch.randn(3, 1024, device="cuda")
    xp = torch.empty(3, 1024, dtype=torch.float16, device="cuda")
    BK.to_xp2(x, xp, 3)
    ok &= bool(torch.equal(xp.float(), x.half().float()[:, order]))
    print("XP2 order", ok, flush=True)
    for qtype in (Q4, Q6):
        mats = [K.QTensor.from_raw(qtype, r, 1024, random_raw(qtype, r, 1024, rng)) for r in (300, 256, 4096)]
        refs = [m.dequant(dtype=torch.float16).float() for m in mats]
        for T in (1, 9, 48, 64):
            x = torch.randn(T, 1024, device="cuda") * 0.5
            xp = torch.empty(T, 1024, dtype=torch.float16, device="cuda")
            BK.to_xp2(x, xp, T)
            for splits in (1, 2, 4):
                outs = [torch.randn(T, m.rows, device="cuda") for m in mats]
                base = [o.clone() for o in outs]
                plan = BK.GemmPlan3([(mats[0], outs[0], True), (mats[1], outs[1], False), (mats[2], outs[2], True)],
                                    "cuda", splits=splits)
                plan(xp, T)
                errs = []
                for i, (m, ref) in enumerate(zip(mats, refs)):
                    want = x.half().float() @ ref.t() + (base[i] if i != 1 else 0)
                    errs.append(float((outs[i] - want).abs().max() / want.abs().max()))
                ok &= max(errs) < 2e-3
                report["checks"].append({"qtype": qtype, "T": T, "splits": splits, "errs": errs})
                print(f"check q{qtype} T {T:>2} splits {splits}: " + " ".join(f"{e:.1e}" for e in errs), flush=True)
    print("CHECKS", "PASS" if ok else "FAIL", flush=True)
    groups = []
    for name, shapes, count in GROUPS:
        groups.append((name, [K.QTensor.from_raw(q, r, c, random_raw(q, r, c, rng)) for r, c, q in shapes], count))
    for T in (int(t) for t in args.tokens.split(",")):
        step = {2: 0.0, 3: 0.0}
        for name, mats, count in groups:
            xp = (torch.randn(T, mats[0].cols, device="cuda") * 0.5).half()
            outs = [torch.zeros(64, m.rows, device="cuda") for m in mats]
            row = {}
            for version, cls in ((2, BK.GemmPlan), (3, BK.GemmPlan3)):
                plan = cls([(m, o, False) for m, o in zip(mats, outs)], "cuda")
                seconds = timeit(lambda: plan(xp, T))
                step[version] += seconds * count
                row[version] = (seconds, plan.splits, plan.units)
            macs = sum(m.rows * m.cols for m in mats) * T
            print(f"T {T:>2} {name:<12} v2 {row[2][0] * 1e3:7.3f} ms  v3 {row[3][0] * 1e3:7.3f} ms "
                  f"({2 * macs / row[3][0] / 1e12:5.2f} TFLOPS, splits {row[3][1]}, units {row[3][2]})  x{count}",
                  flush=True)
            report["times"].append({"group": name, "T": T, "v2_ms": round(row[2][0] * 1e3, 3),
                                    "v3_ms": round(row[3][0] * 1e3, 3)})
        report["step_ms"][T] = {v: round(s * 1e3, 1) for v, s in step.items()}
        print(f"T {T:>2}: one step's matrices v2 {step[2] * 1e3:.1f} ms, v3 {step[3] * 1e3:.1f} ms -> "
              f"{T / step[3]:.0f} tok/s (matrices only)", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
