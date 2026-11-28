"""Hand-written W4A16 tensor-core GEMM (``qwen35.batch_kernels``) on the A2: correctness and speed.

Same random Q4_K / Q6_K matrices and reference as ``bgemm_bench.py`` (the prefill dequant kernels'
fp16 weights times the activations, fp32), activations passed through ``to_xp`` (byte-pair order).
Prints per-shape times at B tokens and the sum over one decode step's matrices.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bgemm_bench import SHAPES, random_raw, timeit  # noqa: E402

from deepinfer.qwen35 import batch_kernels as BK  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", default="16,32,48,64")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    report = {"gpu": torch.cuda.get_device_name(0), "checks": [], "step_ms": {}, "times": []}
    for qtype in (K.GGML_Q4_K, K.GGML_Q6_K):
        rows, cols = 300, 1024                       # 300: a partial last CTA
        qt = K.QTensor.from_raw(qtype, rows, cols, random_raw(qtype, rows, cols, rng))
        w = qt.dequant(dtype=torch.float16).float()
        for T in (1, 5, 8, 31, 48, 64):
            x = torch.randn(T, cols, device="cuda") * 0.5
            xp = torch.empty(T, cols, dtype=torch.float16, device="cuda")
            BK.to_xp(x, xp, T)
            ref = x.half().float() @ w.t()
            out = torch.zeros(T, rows, device="cuda")
            BK.gemm(qt, xp, out, T)
            err = float((out - ref).abs().max() / ref.abs().max())
            base = torch.randn(T, rows, device="cuda")
            out2 = base.clone()
            BK.gemm(qt, xp, out2, T, accumulate=True)
            err2 = float((out2 - base - ref).abs().max() / ref.abs().max())
            report["checks"].append({"qtype": qtype, "T": T, "max_rel_err": err, "accumulate_err": err2})
            print(f"check qtype {qtype} T {T:>2}: max rel err {err:.2e}, accumulate {err2:.2e}", flush=True)
        # XP order round trip
        order = BK.xp_order(cols, "cuda")
        x = torch.randn(3, cols, device="cuda")
        xp = torch.empty(3, cols, dtype=torch.float16, device="cuda")
        BK.to_xp(x, xp, 3)
        assert torch.equal(xp.float(), x.half().float()[:, order]), "XP order"
    mats = {}
    for name, rows, cols, qtype, count in SHAPES:
        mats[name] = (K.QTensor.from_raw(qtype, rows, cols, random_raw(qtype, rows, cols, rng)), count)
    for T in (int(t) for t in args.tokens.split(",")):
        step = 0.0
        for name, (qt, count) in mats.items():
            xp = (torch.randn(T, qt.cols, device="cuda") * 0.5).half()
            out = torch.zeros(T, qt.rows, device="cuda")
            seconds = timeit(lambda: BK.gemm(qt, xp, out, T))
            tflops = 2 * qt.rows * qt.cols * T / seconds / 1e12
            print(f"T {T:>2} {name:<15} {seconds * 1e3:7.3f} ms {qt.nbytes / seconds / 1e9:6.1f} GB/s "
                  f"{tflops:5.2f} TFLOPS  x{count}", flush=True)
            report["times"].append({"matrix": name, "T": T, "ms": round(seconds * 1e3, 3), "TFLOPS": round(tflops, 2)})
            step += seconds * count
        report["step_ms"][T] = round(step * 1e3, 1)
        print(f"T {T:>2}: matrices of one decode step {step * 1e3:.1f} ms -> {T / step:.0f} tok/s (matrices only)",
              flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
