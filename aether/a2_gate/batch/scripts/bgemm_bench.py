"""Batched W4A16 GEMM (``qwen35.batch_gemm``) on the A2: correctness vs the dequant kernels, and speed.

Random Q4_K / Q6_K blocks (sane fp16 scales) are repacked into the fast path's Q4R / Q6R layouts by
its own ``QTensor.from_raw``; the reference is ``QTensor.dequant`` (the prefill path's fp16 weights)
times the fp16 activations in fp32.  Timed for the 9B's matrix shapes at several token counts and
launch settings; prints the time a whole decode step's matrices would take at each B.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepinfer.qwen35 import batch_gemm  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402

# (name, rows, cols, qtype, count per decode step) for Nyx-RP-9B; the per-layer counts are
# 8 full-attention + 24 delta-net layers; ffn_down is Q6_K in some layers, counted as Q4_K here
SHAPES = [
    ("ffn_gate+up", 12288, 4096, K.GGML_Q4_K, 64),
    ("ffn_down", 4096, 12288, K.GGML_Q4_K, 32),
    ("attn_qkv(gdn)", 8192, 4096, K.GGML_Q4_K, 24),
    ("attn_gate(gdn)", 4096, 4096, K.GGML_Q4_K, 24),
    ("ssm_out", 4096, 4096, K.GGML_Q4_K, 24),
    ("attn_q(full)", 8192, 4096, K.GGML_Q4_K, 8),
    ("attn_kv(full)", 1024, 4096, K.GGML_Q4_K, 16),
    ("attn_output", 4096, 4096, K.GGML_Q4_K, 8),
    ("output(head)", 248320, 4096, K.GGML_Q6_K, 1),
]


def random_raw(qtype: int, rows: int, cols: int, rng: np.random.Generator) -> torch.Tensor:
    nb = cols // 256
    n = rows * nb
    if qtype == K.GGML_Q4_K:
        raw = rng.integers(0, 256, size=(n, 144), dtype=np.uint8)
        dd = np.empty((n, 2), dtype=np.float16)
        dd[:, 0] = rng.uniform(0.0005, 0.004, n)
        dd[:, 1] = rng.uniform(0.0005, 0.004, n)
        raw[:, :4] = dd.view(np.uint8).reshape(n, 4)
    else:
        raw = rng.integers(0, 256, size=(n, 210), dtype=np.uint8)
        raw[:, 192:208] = rng.integers(-40, 40, size=(n, 16)).astype(np.int8).view(np.uint8)
        raw[:, 208:210] = rng.uniform(0.0005, 0.003, n).astype(np.float16).view(np.uint8).reshape(n, 2)
    return torch.from_numpy(raw.reshape(-1)).cuda()


def timeit(fn, repeats: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", default="16,32,48,64")
    parser.add_argument("--configs", default="64:4:2,128:4:2,128:8:2,128:8:3,256:8:2")
    parser.add_argument("--head-rows", type=int, default=248320)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    report = {"gpu": torch.cuda.get_device_name(0), "checks": [], "times": []}
    tokens = [int(t) for t in args.tokens.split(",")]
    configs = [tuple(int(v) for v in c.split(":")) for c in args.configs.split(",")]
    # correctness on two small matrices of each type
    for qtype in (K.GGML_Q4_K, K.GGML_Q6_K):
        rows, cols = 512, 1024
        qt = K.QTensor.from_raw(qtype, rows, cols, random_raw(qtype, rows, cols, rng))
        w = qt.dequant(dtype=torch.float16).float()
        for T in (1, 7, 48, 64):
            x = (torch.randn(T, cols, device="cuda") * 0.5).half()
            ref = x.float() @ w.t()
            out = torch.zeros(T, rows, device="cuda")
            batch_gemm.gemm(qt, x, out)
            err = float(((out - ref).abs().max() / ref.abs().max()))
            acc0 = torch.randn(T, rows, device="cuda")
            out2 = acc0.clone()
            batch_gemm.gemm(qt, x, out2, accumulate=True)
            err2 = float(((out2 - acc0 - ref).abs().max() / ref.abs().max()))
            report["checks"].append({"qtype": int(qtype), "T": T, "max_rel_err": err, "accumulate_err": err2})
            print(f"check qtype {qtype} T {T}: max rel err {err:.2e}, accumulate {err2:.2e}", flush=True)
        del qt
    # speed
    mats = {}
    for name, rows, cols, qtype, count in SHAPES:
        if name == "output(head)":
            rows = args.head_rows
        mats[name] = (K.QTensor.from_raw(qtype, rows, cols, random_raw(qtype, rows, cols, rng)), count)
    print(f"weights {sum(q.nbytes for q, _ in mats.values()) / 2**30:.2f} GiB allocated", flush=True)
    for T in tokens:
        best_step = 0.0
        for name, (qt, count) in mats.items():
            x = (torch.randn(T, qt.cols, device="cuda") * 0.5).half()
            out = torch.zeros(T, qt.rows, device="cuda")
            best = None
            for block_n, warps, stages in configs:
                try:
                    seconds = timeit(lambda: batch_gemm.gemm(qt, x, out, block_n=block_n, num_warps=warps,
                                                              num_stages=stages))
                except Exception as error:  # noqa: BLE001 - e.g. out of shared memory
                    print(f"  {name} T{T} {block_n}/{warps}/{stages}: {str(error)[:100]}", flush=True)
                    continue
                gbps = qt.nbytes / seconds / 1e9
                tflops = 2 * qt.rows * qt.cols * T / seconds / 1e12
                report["times"].append({"matrix": name, "T": T, "block_n": block_n, "warps": warps,
                                        "stages": stages, "ms": round(seconds * 1e3, 3),
                                        "GBps": round(gbps, 1), "TFLOPS": round(tflops, 2)})
                if best is None or seconds < best[0]:
                    best = (seconds, block_n, warps, stages, gbps, tflops)
            if best:
                print(f"T {T:>2} {name:<15} best {best[0] * 1e3:7.3f} ms ({best[1]}/{best[2]}/{best[3]}) "
                      f"{best[4]:6.1f} GB/s {best[5]:5.2f} TFLOPS  x{count}", flush=True)
                best_step += best[0] * count
        print(f"T {T:>2}: matrices of one decode step {best_step * 1e3:.1f} ms -> {T / best_step:.0f} tok/s "
              f"(matrices only)", flush=True)
        report.setdefault("step_ms", {})[T] = round(best_step * 1e3, 1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
