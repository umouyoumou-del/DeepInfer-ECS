"""Where the v3 GEMM loses against the tensor-core peak: timed variants with parts of the work removed.

base       the production kernel (bgemm3_q12_n8, gate+up of the 9B, T = 64)
nodeq      weight bytes fed to the MMAs as they are (no lop3 / hsub2 / hfma2 dequant)
halfmma    only the low-nibble MMAs (half the MMAs and half the dequant)
noload     the first stage loaded, every later step computes on it (no cp.async traffic)
noload_ns  noload without the two __syncthreads per step
peak       a register-only loop of independent m16n8k16 MMAs (fp32 accumulate)
Also prints registers / spills of the production kernels.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bgemm_bench import random_raw  # noqa: E402

from deepinfer.qwen35 import batch_kernels as BK  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402

import cupy as cp  # noqa: E402

PRE = "#ifndef INFINITY\n#define INFINITY __int_as_float(0x7f800000)\n#endif\n"
DEQ_OLD = [
    "lo[rr][0] = h2u(__hfma2(__hsub2(u2h(lop3_or(v, 0x000F000Fu, 0x64006400u)), k1024), ra[i][rr][jj], rm[i][rr][jj]));",
    "lo[rr][1] = h2u(__hfma2(__hsub2(u2h(lop3_or(v8, 0x000F000Fu, 0x64006400u)), k1024), ra[i][rr][jj], rm[i][rr][jj]));",
    "hi[rr][0] = h2u(__hfma2(__hsub2(u2h(lop3_or(v, 0x00F000F0u, 0x64006400u)), k1024), rh[i][rr][jj], rn[i][rr][jj]));",
    "hi[rr][1] = h2u(__hfma2(__hsub2(u2h(lop3_or(v8, 0x00F000F0u, 0x64006400u)), k1024), rh[i][rr][jj], rn[i][rr][jj]));",
]
DEQ_NEW = ["lo[rr][0] = v;", "lo[rr][1] = v8;", "hi[rr][0] = v ^ 0x00F000F0u;", "hi[rr][1] = v8 ^ 0x00F000F0u;"]
MMA2 = "for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }"
LOAD_OLD = "      if (it + 1 < steps) {\n        const int nx = it + 1;\n        stage_load3<QT, NT>"
LOAD_NEW = "      if (it + 1 < steps && it < 0) {\n        const int nx = it + 1;\n        stage_load3<QT, NT>"
PEAK = r"""
extern "C" __global__ void __launch_bounds__(256) mma_peak(float* out, int iters) {
  float acc[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
  const u32 t = threadIdx.x;
  const u32 a[4] = {0x3c003c00u ^ (t & 7), 0x3c003c00u, 0x38003800u, 0x3c003c00u};
  const u32 b[2] = {0x3c003c00u, 0x34003400u ^ (t & 3)};
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int n = 0; n < 16; ++n) mma_nv(acc[n], a, b);
  }
  float s = 0.f;
#pragma unroll
  for (int n = 0; n < 16; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) s += acc[n][e];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
"""


def variant(name: str) -> str:
    src = BK.SRC
    if name in ("nodeq",):
        for o, n in zip(DEQ_OLD, DEQ_NEW):
            assert src.count(o) == 1, o
            src = src.replace(o, n)
    if name == "halfmma":
        a = src.index("void stage_compute3")
        b = src.index("void bgemm3_body")
        sec = src[a:b]
        assert sec.count(MMA2) == 2
        src = src[:a] + sec.replace(MMA2, "") + src[b:]
    if name in ("noload", "noload_ns"):
        assert src.count(LOAD_OLD) == 1
        src = src.replace(LOAD_OLD, LOAD_NEW)
    if name == "noload_ns":
        body = src[src.index("void bgemm3_body"):]
        old = "      __syncthreads();\n      stage_compute3<QT, NT>(smem + (it & 1) * STAGE, acc);\n      __syncthreads();"
        assert body.count(old) == 1
        src = src.replace(old, "      stage_compute3<QT, NT>(smem + (it & 1) * STAGE, acc);")
    return src + PEAK


def main() -> None:
    rng = np.random.default_rng(0)
    T = 64
    gate = K.QTensor.from_raw(K.GGML_Q4_K, 12288, 4096, random_raw(K.GGML_Q4_K, 12288, 4096, rng))
    up = K.QTensor.from_raw(K.GGML_Q4_K, 12288, 4096, random_raw(K.GGML_Q4_K, 12288, 4096, rng))
    x = torch.randn(T, 4096, device="cuda") * 0.5
    xp = torch.empty(T, 4096, dtype=torch.float16, device="cuda")
    BK.to_xp2(x, xp, T)
    o1 = torch.zeros(T, 12288, device="cuda")
    o2 = torch.zeros(T, 12288, device="cuda")
    plan = BK.GemmPlan3([(gate, o1, False), (up, o2, False)], torch.device("cuda"))
    print(f"plan: {plan.units} units, splits {plan.splits}", flush=True)
    R = plan.rows_per_tile
    stage = R * 80 + R * 8 + R * 4
    smem = 2 * (stage + 8 * 8 * BK.XP_STRIDE * 2)
    flops = 2 * 2 * 12288 * 4096 * T
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["base", "nodeq", "halfmma", "noload", "noload_ns"]
    for name in names:
        mod = cp.RawModule(code=PRE + variant(name), options=("--std=c++17",))
        fn = mod.get_function("bgemm3_q12_n8")
        fn.max_dynamic_shared_size_bytes = smem
        if name == "base":
            for kn in ("bgemm3_q12_n8", "bgemm3_q14_n8", "bgdn_step", "to_xp2"):
                f = mod.get_function(kn)
                print(f"  {kn:<14} regs {f.num_regs:3d}  local(spill) {f.local_size_bytes} B  "
                      f"max threads {f.max_threads_per_block}", flush=True)
        args = (K.ptr(plan.table), np.int32(plan.nseg), np.int32(plan.splits), np.int32(plan.nb), K.ptr(xp),
                np.int32(T), np.int32(xp.stride(0)), K.ptr(plan.ws), np.int32(plan.total_rows))

        def run():
            with K._stream():
                fn((plan.units,), (R,), args, shared_mem=smem)

        for _ in range(3):
            run()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(30):
            run()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 30
        scale = 0.5 if name == "halfmma" else 1.0
        print(f"{name:<10} {ms:7.3f} ms  {flops * scale / ms / 1e9:6.2f} TFLOPS (of the MMAs it runs)", flush=True)
        if name == "base":
            out = torch.zeros(40 * 256, device="cuda")
            pk = mod.get_function("mma_peak")
            iters = 4000
            for blocks in (10, 20, 40):
                pk((blocks,), (256,), (K.ptr(out), np.int32(iters)))
                torch.cuda.synchronize()
                s.record()
                pk((blocks,), (256,), (K.ptr(out), np.int32(iters)))
                e.record()
                torch.cuda.synchronize()
                pms = s.elapsed_time(e)
                pf = blocks * 8 * iters * 16 * 2 * 16 * 8 * 16
                print(f"peak       {blocks:3d} CTAs x 8 warps: {pf / pms / 1e9:6.2f} TFLOPS", flush=True)


if __name__ == "__main__":
    main()
