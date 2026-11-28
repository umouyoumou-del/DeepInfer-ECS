"""Feasibility of an int8 tensor-core GEMM on the A2: IMMA peak rates, and IMMA with a Q4_K / Q6_K style
float epilogue per sub-block (magic-number int -> float, scale product, FMA, min-term FMA), with the
operands and scales read from shared memory every step as a real kernel would."""

from __future__ import annotations

import numpy as np
import torch
import cupy as cp

SRC = r"""
typedef unsigned int u32;
__device__ __forceinline__ void imma32(int* d, const u32* a, const u32* b, const int* c) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                 "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
__device__ __forceinline__ void imma16(int* d, const u32* a, u32 b, const int* c) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(b), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
__device__ __forceinline__ void imma32_acc(int* d, const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void imma16_acc(int* d, const u32* a, u32 b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(b));
}

extern "C" __global__ void __launch_bounds__(256) peak32(int* out, int iters) {
  int acc[16][4];
  for (int n = 0; n < 16; ++n) for (int e = 0; e < 4; ++e) acc[n][e] = 0;
  const u32 t = threadIdx.x;
  const u32 a[4] = {t, t * 3u, t * 5u, t * 7u}, b[2] = {t * 11u, t * 13u};
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int n = 0; n < 16; ++n) imma32_acc(acc[n], a, b);
  }
  int s = 0;
  for (int n = 0; n < 16; ++n) for (int e = 0; e < 4; ++e) s += acc[n][e];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
extern "C" __global__ void __launch_bounds__(256) peak16(int* out, int iters) {
  int acc[16][4];
  for (int n = 0; n < 16; ++n) for (int e = 0; e < 4; ++e) acc[n][e] = 0;
  const u32 t = threadIdx.x;
  const u32 a[2] = {t, t * 3u};
  const u32 b = t * 11u;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int n = 0; n < 16; ++n) imma16_acc(acc[n], a, b);
  }
  int s = 0;
  for (int n = 0; n < 16; ++n) for (int e = 0; e < 4; ++e) s += acc[n][e];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

// Q4_K-like: warp = 32 rows (2 m-tiles) x 64 tokens (8 n-tiles); per 32-k step: A from smem (4 words per m-tile,
// nibble masks), B 2 words per n-tile, scales per (row, j) and (token, j) from smem, 16 IMMA + 4-op epilogue.
extern "C" __global__ void __launch_bounds__(256) epi_q4(float* out, int iters, int mode) {
  __shared__ u32 sw[4][256 * 4];        // 8 steps of weights: 256 rows x 16 B
  __shared__ u32 sxq[4][64 * 9];        // activations: 64 tokens x 32 B (+4 B pad)
  __shared__ float2 srs[4][256];        // (d*sc, -dmin*m) per row
  __shared__ float2 sts[4][64];         // (dx, sx) per token
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
  for (int i = tid; i < 4 * 256 * 4; i += 256) (&sw[0][0])[i] = i * 2654435761u;
  for (int i = tid; i < 4 * 64 * 9; i += 256) (&sxq[0][0])[i] = i * 2246822519u;
  for (int i = tid; i < 4 * 256; i += 256) (&srs[0][0])[i] = make_float2(1e-3f * (i & 7), -1e-4f * (i & 3));
  for (int i = tid; i < 4 * 64; i += 256) (&sts[0][0])[i] = make_float2(1e-2f * (i & 5), 1e-1f * (i & 3));
  __syncthreads();
  float acc[2][8][4];
  for (int i = 0; i < 2; ++i) for (int n = 0; n < 8; ++n) for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  const int cm[4] = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};
  for (int it = 0; it < iters; ++it) {
    const int s = it & 3;
    u32 A[2][4];
    float2 rs[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = warp * 32 + i * 16 + g;
      const u32 w0 = sw[s][r * 4 + c], w1 = sw[s][(r + 8) * 4 + c];
      const u32 w2 = sw[s][r * 4 + ((c + 1) & 3)], w3 = sw[s][(r + 8) * 4 + ((c + 1) & 3)];
      A[i][0] = w0 & 0x0F0F0F0Fu; A[i][1] = w1 & 0x0F0F0F0Fu; A[i][2] = w2 & 0x0F0F0F0Fu; A[i][3] = w3 & 0x0F0F0F0Fu;
      rs[i][0] = srs[s][r]; rs[i][1] = srs[s][r + 8];
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int tk = n * 8 + g;
      const u32 B[2] = {sxq[s][tk * 9 + c], sxq[s][tk * 9 + 4 + c]};
      const float2 ts0 = sts[s][n * 8 + 2 * c], ts1 = sts[s][n * 8 + 2 * c + 1];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int d[4];
        imma32(d, A[i], B, cm);
        if (mode == 0) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 r = rs[i][e >> 1], tt = (e & 1) ? ts1 : ts0;
            const float cf = __int_as_float(d[e]) - 12582912.f;
            acc[i][n][e] = fmaf(r.x * tt.x, cf, acc[i][n][e]);
            acc[i][n][e] = fmaf(r.y, tt.y, acc[i][n][e]);
          }
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[i][n][e] += __int_as_float(d[e]);
        }
      }
    }
  }
  float sum = 0.f;
  for (int i = 0; i < 2; ++i) for (int n = 0; n < 8; ++n) for (int e = 0; e < 4; ++e) sum += acc[i][n][e];
  out[blockIdx.x * blockDim.x + tid] = sum;
}

// Q6_K-like: 16-k steps (one weight scale per 16), m16n8k16, 3-op epilogue (no min term)
extern "C" __global__ void __launch_bounds__(256) epi_q6(float* out, int iters) {
  __shared__ u32 sw[4][256 * 4];
  __shared__ u32 sxq[4][64 * 5];
  __shared__ float srs[4][256];
  __shared__ float sts[4][64];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
  for (int i = tid; i < 4 * 256 * 4; i += 256) (&sw[0][0])[i] = i * 2654435761u;
  for (int i = tid; i < 4 * 64 * 5; i += 256) (&sxq[0][0])[i] = i * 2246822519u;
  for (int i = tid; i < 4 * 256; i += 256) (&srs[0][0])[i] = 1e-3f * (i & 7);
  for (int i = tid; i < 4 * 64; i += 256) (&sts[0][0])[i] = 1e-2f * (i & 5);
  __syncthreads();
  float acc[2][8][4];
  for (int i = 0; i < 2; ++i) for (int n = 0; n < 8; ++n) for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  const int cm[4] = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};
  for (int it = 0; it < iters; ++it) {
    const int s = it & 3;
    u32 A[2][2];
    float rs[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = warp * 32 + i * 16 + g;
      const u32 w0 = sw[s][r * 4 + c], w1 = sw[s][(r + 8) * 4 + c];
      A[i][0] = (w0 & 0x0F0F0F0Fu) | ((w0 >> 2) & 0x30303030u);
      A[i][1] = (w1 & 0x0F0F0F0Fu) | ((w1 >> 2) & 0x30303030u);
      rs[i][0] = srs[s][r]; rs[i][1] = srs[s][r + 8];
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int tk = n * 8 + g;
      const u32 B = sxq[s][tk * 5 + c];
      const float ts0 = sts[s][n * 8 + 2 * c], ts1 = sts[s][n * 8 + 2 * c + 1];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int d[4];
        imma16(d, A[i], B, cm);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float cf = __int_as_float(d[e]) - 12582912.f;
          acc[i][n][e] = fmaf(rs[i][e >> 1] * ((e & 1) ? ts1 : ts0), cf, acc[i][n][e]);
        }
      }
    }
  }
  float sum = 0.f;
  for (int i = 0; i < 2; ++i) for (int n = 0; n < 8; ++n) for (int e = 0; e < 4; ++e) sum += acc[i][n][e];
  out[blockIdx.x * blockDim.x + tid] = sum;
}
"""


def main() -> None:
    mod = cp.RawModule(code=SRC, options=("--std=c++17",))
    out = cp.zeros(40 * 256, dtype=cp.float32)
    s, e = cp.cuda.Event(), cp.cuda.Event()

    def run(name, blocks, iters, macs_per_iter_per_warp, *extra):
        fn = mod.get_function(name)
        fn((blocks,), (256,), (out, np.int32(iters), *extra))
        cp.cuda.runtime.deviceSynchronize()
        s.record()
        fn((blocks,), (256,), (out, np.int32(iters), *extra))
        e.record()
        e.synchronize()
        ms = cp.cuda.get_elapsed_time(s, e)
        tops = 2 * blocks * 8 * iters * macs_per_iter_per_warp / ms / 1e9
        print(f"{name:<8} {str(extra):<10} {blocks:3d} CTAs: {ms:8.3f} ms  {tops:6.2f} TOPS  "
              f"(regs {fn.num_regs}, spill {fn.local_size_bytes} B)", flush=True)

    for blocks in (10, 20):
        run("peak32", blocks, 4000, 16 * 16 * 8 * 32)
        run("peak16", blocks, 4000, 16 * 16 * 8 * 16)
    for blocks in (10, 20):
        run("epi_q4", blocks, 4000, 16 * 16 * 8 * 32, np.int32(0))
        run("epi_q4", blocks, 4000, 16 * 16 * 8 * 32, np.int32(1))
        run("epi_q6", blocks, 4000, 16 * 16 * 8 * 16)


if __name__ == "__main__":
    main()
