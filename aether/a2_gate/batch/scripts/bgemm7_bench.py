"""Stream-K GEMM (``GemmPlan7``) vs ``GemmPlan6`` on the A2: accuracy vs the fp16-dequant reference,
determinism, and time per matrix group of a 9B decode step (with the real model's Q6_K matrices)."""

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
GROUPS = [   # per decode step of Nyx-RP-9B (32 layers: 8 attention, 24 delta-net; Q6_K where the GGUF has it)
    ("gate+up", [(12288, 4096, Q4), (12288, 4096, Q4)], 32),
    ("ffn_down q4", [(4096, 12288, Q4)], 16),
    ("ffn_down q6", [(4096, 12288, Q6)], 16),
    ("gdn qkv+z q4", [(8192, 4096, Q4), (4096, 4096, Q4), (32, 4096, Q4), (32, 4096, Q4)], 12),
    ("gdn z q4", [(4096, 4096, Q4), (32, 4096, Q4), (32, 4096, Q4)], 12),
    ("gdn qkv q6", [(8192, 4096, Q6)], 12),
    ("ssm_out", [(4096, 4096, Q4)], 24),
    ("attn q+k(+v)", [(8192, 4096, Q4), (1024, 4096, Q4), (1024, 4096, Q4)], 4),
    ("attn q+k", [(8192, 4096, Q4), (1024, 4096, Q4)], 4),
    ("attn v q6", [(1024, 4096, Q6)], 4),
    ("attn_output", [(4096, 4096, Q4)], 8),
    ("head", [(248320, 4096, Q6)], 1),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="64")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    report = {"checks": [], "times": []}
    ok = True
    for qtype in (Q4, Q6):
        mats = [K.QTensor.from_raw(qtype, r, 1024, random_raw(qtype, r, 1024, rng)) for r in (300, 256, 4096)]
        refs = [m.dequant(dtype=torch.float16).float() for m in mats]
        for T in (1, 9, 48, 64):
            x = torch.randn(T, 1024, device="cuda") * 0.5
            xp = torch.empty(T, 1024, dtype=torch.float16, device="cuda")
            BK.to_xp2(x, xp, T)
            for ctas in (10, 7, 3):
                base = [torch.randn(T, m.rows, device="cuda") for m in mats]
                runs = []
                for _ in range(2):
                    outs = [b.clone() for b in base]
                    plan = BK.GemmPlan7([(mats[0], outs[0], True), (mats[1], outs[1], False), (mats[2], outs[2], True)],
                                        "cuda", ctas=ctas)
                    plan(xp, T)
                    runs.append(outs)
                det = all(torch.equal(a, b) for a, b in zip(*runs))
                errs = []
                for i, (m, ref) in enumerate(zip(mats, refs)):
                    want = x.half().float() @ ref.t() + (base[i] if i != 1 else 0)
                    errs.append(float((runs[0][i] - want).abs().max() / want.abs().max()))
                good = det and max(errs) < 2e-3
                ok &= good
                report["checks"].append({"qtype": qtype, "T": T, "ctas": ctas, "errs": errs, "deterministic": det,
                                         "pieces": plan.pieces, "split_tiles": plan.nfix})
                print(f"check q{qtype} T {T:>2} ctas {ctas:>2}: err " + " ".join(f"{e:.1e}" for e in errs)
                      + f"  det {det}  pieces {plan.pieces} split {plan.nfix}", flush=True)
    print("CHECKS", "PASS" if ok else "FAIL", flush=True)
    for T in (int(t) for t in args.tokens.split(",")):
        step = {"v6": 0.0, "v7": 0.0}
        for name, shapes, count in GROUPS:
            mats = [K.QTensor.from_raw(q, r, c, random_raw(q, r, c, rng)) for r, c, q in shapes]
            xp = (torch.randn(T, mats[0].cols, device="cuda") * 0.5).half()
            outs = [torch.zeros(64, m.rows, device="cuda") for m in mats]
            p6 = BK.GemmPlan6([(m, o, False) for m, o in zip(mats, outs)], "cuda")
            p7 = BK.GemmPlan7([(m, o, False) for m, o in zip(mats, outs)], "cuda")
            t6 = timeit(lambda: p6(xp, T), repeats=7)
            t7 = timeit(lambda: p7(xp, T), repeats=7)
            step["v6"] += t6 * count
            step["v7"] += t7 * count
            macs = sum(m.rows * m.cols for m in mats) * T
            print(f"T {T:>2} {name:<13} v6 {t6 * 1e3:7.3f} ms (splits {p6.splits}, units {p6.units})  "
                  f"v7 {t7 * 1e3:7.3f} ms ({2 * macs / t7 / 1e12:5.2f} TFLOPS, {p7.pieces} pieces, "
                  f"{p7.nfix} split tiles)  x{count}", flush=True)
            report["times"].append({"group": name, "T": T, "v6_ms": round(t6 * 1e3, 3), "v7_ms": round(t7 * 1e3, 3)})
            del mats, p6, p7
            torch.cuda.empty_cache()
        print(f"T {T:>2}: one step's matrices v6 {step['v6'] * 1e3:.1f} ms, v7 {step['v7'] * 1e3:.1f} ms -> "
              f"{T / step['v7']:.0f} tok/s (matrices only)", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
