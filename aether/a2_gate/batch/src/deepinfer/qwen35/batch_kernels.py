"""CUDA kernels for batched decode of many sequences on the fast Qwen3.5 path (SM86, NVRTC via CuPy).

**GEMM (W4A16 on the tensor cores).**  ``bgemm_q4r`` / ``bgemm_q6r`` multiply up to 64 tokens by one
matrix in the fast path's own GEMV layout (Q4R / Q6R, ``kernels.py``), so no second copy of the
weights exists.  A CTA owns 128 rows (4 warps x 32) and every token; each half super-block (64
weight bytes per row) is staged in shared memory with the tokens' activations, dequantized to fp16
in registers and fed to ``mma.sync.m16n8k16`` (fp32 accumulation).

The K order of the MMAs follows the bytes: a byte holds two weights 32 apart (64j + e and
64j + 32 + e for byte 32j + e, in Q4R and in Q6R alike), so activations are stored in
**byte-pair order** ("XP": element 256b + 2p + h is the activation of weight h of byte p of
super-block b) and a byte dequantizes straight into the half2 an MMA operand register holds.
Thread (g, c) of a warp takes bytes 4c .. 4c+3 of each 16-byte chunk: one 32-bit load per row,
one 16-byte load per token.

Dequantization is exact up to the fp16 rounding of the result: nibbles become 1024 + q with an
OR (``0x6400``), the 1024 is subtracted exactly, and one half2 FMA applies ``d*sc`` and ``dmin*m``
(those two rounded to fp16 first).  ``batch_gemm_ref`` in the tests reproduces it.

**Other per-step kernels** take ``B`` independent sequences, one token each: the gated delta-net
update and full-attention decode of ``ops.py`` with a sequence index on the grid, RMSNorm / SiLU
gates that write XP activations, and a greedy argmax per row.
"""

from __future__ import annotations

import numpy as np
import torch

from . import kernels as K

SRC = r"""
#include <cuda_fp16.h>
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned int u32;
typedef long long i64;

__device__ __forceinline__ float silu_f(float v) { return v / (1.f + __expf(-v)); }
#define QS_STRIDE 80          // bytes per staged weight row (64 + 16 pad: conflict-free 32-bit loads)
#define XP_STRIDE 160         // halves per staged token row (128 + 32 pad: conflict-free 16-byte loads)
#define CTA_ROWS 128

__device__ __forceinline__ void mma16816(float* c, const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ u32 h2u(half2 h) { return *reinterpret_cast<u32*>(&h); }
__device__ __forceinline__ half2 u2h(u32 u) { return *reinterpret_cast<half2*>(&u); }

// byte v -> half2 (lo nibble, hi nibble) as exact integers in fp16
__device__ __forceinline__ half2 nib2h(u32 v) {
  const u32 t = (v & 0x0Fu) | ((v & 0xF0u) << 12) | 0x64006400u;
  return __hsub2(u2h(t), u2h(0x64006400u));
}

// Q4R: rows [row0, row0 + 128) of a [N][K] matrix.  Shared memory per CTA: qs 128 x 80 B, scale/min
// half2 pairs 128 x 2 x 2, activations NT*8 x 160 halves.
template <int NT>
__device__ __forceinline__ void bgemm_q4r_body(const u8* __restrict__ qs, const u32* __restrict__ sm,
    const u32* __restrict__ dm, const half* __restrict__ xp, float* __restrict__ out, int N, int nb, int T,
    int ldx, int ldo, int accumulate) {
  extern __shared__ __align__(16) unsigned char smem[];
  u8* sq = smem;                                                   // [128][80]
  half2* sa = reinterpret_cast<half2*>(smem + CTA_ROWS * QS_STRIDE);       // [128][2]  d*sc  (lo, hi)
  half2* sc = sa + CTA_ROWS * 2;                                   // [128][2]  dmin*m (lo, hi)
  half* sx = reinterpret_cast<half*>(sc + CTA_ROWS * 2);           // [NT*8][160]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int row0 = blockIdx.x * CTA_ROWS;
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  for (int b = 0; b < nb; ++b) {
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      // stage weights: 128 rows x 64 bytes (4 x 16 B per row)
      for (int i = tid; i < CTA_ROWS * 4; i += blockDim.x) {
        const int r = i >> 2, part = i & 3, row = row0 + r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < N) v = *reinterpret_cast<const uint4*>(qs + ((i64)b * N + row) * 128 + 64 * hf + 16 * part);
        *reinterpret_cast<uint4*>(sq + r * QS_STRIDE + 16 * part) = v;
      }
      // scales of the two 64-weight groups j = 2hf, 2hf + 1 (bytes 32j .. 32j + 31)
      for (int i = tid; i < CTA_ROWS * 2; i += blockDim.x) {
        const int r = i >> 1, jj = i & 1, row = row0 + r;
        half2 a = __float2half2_rn(0.f), m = a;
        if (row < N) {
          const i64 sb = (i64)b * N + row;
          const u32 w = sm[sb * 4 + 2 * hf + jj];
          const float2 dd = __half22float2(u2h(dm[sb]));
          a = __floats2half2_rn(dd.x * (float)(w & 0xff), dd.x * (float)((w >> 8) & 0xff));
          m = __floats2half2_rn(dd.y * (float)((w >> 16) & 0xff), dd.y * (float)(w >> 24));
        }
        sa[r * 2 + jj] = a;
        sc[r * 2 + jj] = m;
      }
      // activations: NT*8 tokens x 128 halves (16 x 16 B per token)
      for (int i = tid; i < NT * 8 * 16; i += blockDim.x) {
        const int t = i >> 4, part = i & 15;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < T) v = *reinterpret_cast<const uint4*>(xp + (i64)t * ldx + 256 * b + 128 * hf + 8 * part);
        *reinterpret_cast<uint4*>(sx + t * XP_STRIDE + 8 * part) = v;
      }
      __syncthreads();
#pragma unroll
      for (int q = 0; q < 4; ++q) {           // 16-byte chunks; bytes 16q + 4c .. +3 for this thread
        const int jj = q >> 1;
        uint4 xb[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n)
          xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 2 * (16 * q + 4 * c));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r0 = warp * 32 + i * 16 + g, r1 = r0 + 8;
          const u32 v0 = *reinterpret_cast<const u32*>(sq + r0 * QS_STRIDE + 16 * q + 4 * c);
          const u32 v1 = *reinterpret_cast<const u32*>(sq + r1 * QS_STRIDE + 16 * q + 4 * c);
          const half2 a0 = sa[r0 * 2 + jj], m0 = __hneg2(sc[r0 * 2 + jj]);
          const half2 a1 = sa[r1 * 2 + jj], m1 = __hneg2(sc[r1 * 2 + jj]);
          u32 wa[4], wb[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            wa[k] = h2u(__hfma2(nib2h(v0 >> (8 * k)), a0, m0));
            wb[k] = h2u(__hfma2(nib2h(v1 >> (8 * k)), a1, m1));
          }
          const u32 A1[4] = {wa[0], wb[0], wa[1], wb[1]};
          const u32 A2[4] = {wa[2], wb[2], wa[3], wb[3]};
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            const u32 B1[2] = {xb[n].x, xb[n].y};
            const u32 B2[2] = {xb[n].z, xb[n].w};
            mma16816(acc[i][n], A1, B1);
            mma16816(acc[i][n], A2, B2);
          }
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
        if (row < N && t < T) {
          float* o = out + (i64)t * ldo + row;
          *o = (accumulate ? *o : 0.f) + acc[i][n][e];
        }
      }
}

// Q6R: same tiling; byte p of a row's ql (lane L = p / 16, k = p % 16) pairs with 2-bit fields of qh byte
// 8L + 4(k/8) + k%4 at shift 2((k/4)%2) (low weight) and +4 (high); scales sc[2L] / sc[2L+1], value d*sc*(q-32)
template <int NT>
__device__ __forceinline__ void bgemm_q6r_body(const u8* __restrict__ ql, const u8* __restrict__ qh,
    const i8* __restrict__ scl, const half* __restrict__ dd, const half* __restrict__ xp, float* __restrict__ out,
    int N, int nb, int T, int ldx, int ldo, int accumulate) {
  extern __shared__ __align__(16) unsigned char smem[];
  u8* sq = smem;                                                   // [128][80] ql
  u8* sh = smem + CTA_ROWS * QS_STRIDE;                            // [128][48] qh (32 used, 16 pad)
  half2* ss = reinterpret_cast<half2*>(sh + CTA_ROWS * 48);         // [128][4]  d*sc (lo, hi) per lane L
  half* sx = reinterpret_cast<half*>(ss + CTA_ROWS * 4);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int row0 = blockIdx.x * CTA_ROWS;
  const int shl = 2 * (c & 1);
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  for (int b = 0; b < nb; ++b) {
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      for (int i = tid; i < CTA_ROWS * 4; i += blockDim.x) {
        const int r = i >> 2, part = i & 3, row = row0 + r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < N) v = *reinterpret_cast<const uint4*>(ql + ((i64)b * N + row) * 128 + 64 * hf + 16 * part);
        *reinterpret_cast<uint4*>(sq + r * QS_STRIDE + 16 * part) = v;
      }
      for (int i = tid; i < CTA_ROWS * 2; i += blockDim.x) {      // qh bytes of lanes 4hf .. 4hf+3: 32 B
        const int r = i >> 1, part = i & 1, row = row0 + r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < N) v = *reinterpret_cast<const uint4*>(qh + ((i64)b * N + row) * 64 + 32 * hf + 16 * part);
        *reinterpret_cast<uint4*>(sh + r * 48 + 16 * part) = v;
      }
      for (int i = tid; i < CTA_ROWS * 4; i += blockDim.x) {      // lanes L = 4hf + ll
        const int r = i >> 2, ll = i & 3, row = row0 + r;
        half2 s = __float2half2_rn(0.f);
        if (row < N) {
          const i64 sb = (i64)b * N + row;
          const float d = __half2float(dd[sb]);
          const int L = 4 * hf + ll;
          s = __floats2half2_rn(d * (float)scl[sb * 16 + 2 * L], d * (float)scl[sb * 16 + 2 * L + 1]);
        }
        ss[r * 4 + ll] = s;
      }
      for (int i = tid; i < NT * 8 * 16; i += blockDim.x) {
        const int t = i >> 4, part = i & 15;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < T) v = *reinterpret_cast<const uint4*>(xp + (i64)t * ldx + 256 * b + 128 * hf + 8 * part);
        *reinterpret_cast<uint4*>(sx + t * XP_STRIDE + 8 * part) = v;
      }
      __syncthreads();
#pragma unroll
      for (int q = 0; q < 4; ++q) {           // chunk q = lane L = 4hf + q of the Q6R layout
        uint4 xb[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n)
          xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 2 * (16 * q + 4 * c));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r0 = warp * 32 + i * 16 + g, r1 = r0 + 8;
          u32 w[2][4];
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int r = rr ? r1 : r0;
            const u32 v = *reinterpret_cast<const u32*>(sq + r * QS_STRIDE + 16 * q + 4 * c);
            const u32 hb = *reinterpret_cast<const u32*>(sh + r * 48 + 8 * q + 4 * (c >> 1));
            const half2 s = ss[r * 4 + q];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const u32 byte = (v >> (8 * k)) & 0xffu, hk = (hb >> (8 * k)) & 0xffu;
              const u32 lo = (byte & 15u) | (((hk >> shl) & 3u) << 4);
              const u32 hi = (byte >> 4) | (((hk >> (shl + 4)) & 3u) << 4);
              const half2 qv = __hsub2(u2h(lo | (hi << 16) | 0x64006400u), u2h(0x64206420u));   // q - 32
              w[rr][k] = h2u(__hmul2(qv, s));
            }
          }
          const u32 A1[4] = {w[0][0], w[1][0], w[0][1], w[1][1]};
          const u32 A2[4] = {w[0][2], w[1][2], w[0][3], w[1][3]};
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            const u32 B1[2] = {xb[n].x, xb[n].y};
            const u32 B2[2] = {xb[n].z, xb[n].w};
            mma16816(acc[i][n], A1, B1);
            mma16816(acc[i][n], A2, B2);
          }
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
        if (row < N && t < T) {
          float* o = out + (i64)t * ldo + row;
          *o = (accumulate ? *o : 0.f) + acc[i][n][e];
        }
      }
}

#define BGEMM_ENTRY(NT) \
extern "C" __global__ void __launch_bounds__(128) bgemm_q4r_n##NT(const u8* qs, const u32* sm, const u32* dm, \
    const half* xp, float* out, int N, int nb, int T, int ldx, int ldo, int accumulate) { \
  bgemm_q4r_body<NT>(qs, sm, dm, xp, out, N, nb, T, ldx, ldo, accumulate); } \
extern "C" __global__ void __launch_bounds__(128) bgemm_q6r_n##NT(const u8* ql, const u8* qh, const i8* sc, \
    const half* dd, const half* xp, float* out, int N, int nb, int T, int ldx, int ldo, int accumulate) { \
  bgemm_q6r_body<NT>(ql, qh, sc, dd, xp, out, N, nb, T, ldx, ldo, accumulate); }
BGEMM_ENTRY(1)
BGEMM_ENTRY(2)
BGEMM_ENTRY(3)
BGEMM_ENTRY(4)
BGEMM_ENTRY(5)
BGEMM_ENTRY(6)
BGEMM_ENTRY(7)
BGEMM_ENTRY(8)

// ------------------------------------------------------------------ v2: pipelined, multi-matrix, split-K
// One launch = up to 4 matrices of one quant type sharing the input (a segment table, like the GEMV's), each cut
// into 128-row tiles x S K-splits ("units"); unit u of segment s covers rows rt*128.. and super-blocks
// [ks*nb/S, (ks+1)*nb/S).  With S == 1 a unit writes (or adds to) its output; with S > 1 it writes a partial
// to ws[ks][t][wrow] and bgemm_reduce sums the S partials in order (deterministic).  Each half super-block is
// staged with cp.async into one of two buffers while the other is multiplied.
#define BSEG 4
#define BSEG_FIELDS 10    // p0 p1 p2 p3 out ldo rows accumulate unit_begin ws_row
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) {
  const u32 s = (u32)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool ok) {
  const u32 s = (u32)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s), "l"(gmem), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem, bool ok) {
  const u32 s = (u32)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void mma_nv(float* c, const u32* a, const u32* b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// stage layout (bytes):  Q4R: qs [128][80] | sm [128][8] | dm [128][4] | xp [NT*8][160 halves]
//                        Q6R: ql [128][80] | qh [128][48] | sc [128][8] | d [128][2] | xp
template <int QT> struct StageGeo;
template <> struct StageGeo<12> { static constexpr int W = 128 * 80 + 128 * 8 + 128 * 4; };
template <> struct StageGeo<14> { static constexpr int W = 128 * 80 + 128 * 48 + 128 * 8 + 128 * 2; };

template <int QT, int NT>
__device__ __forceinline__ void stage_load(unsigned char* st, const i64* seg, int N, i64 b, int hf, int row0,
    const half* __restrict__ xp, int T, int ldx) {
  const int tid = threadIdx.x;
  if (QT == 12) {
    const u8* qs = reinterpret_cast<const u8*>(seg[0]);
    const u8* sm = reinterpret_cast<const u8*>(seg[1]);
    const u8* dm = reinterpret_cast<const u8*>(seg[2]);
    for (int i = tid; i < 128 * 4; i += 128) {
      const int r = i >> 2, part = i & 3, row = row0 + r;
      const bool ok = row < N;
      cp_async16(st + r * 80 + 16 * part, qs + ((ok ? b * N + row : 0) * 128 + 64 * hf + 16 * part), ok);
    }
    {
      const int r = tid, row = row0 + r;
      const bool ok = row < N;
      cp_async8(st + 128 * 80 + r * 8, sm + (ok ? b * N + row : 0) * 16 + 8 * hf, ok);
      cp_async4(st + 128 * 88 + r * 4, dm + (ok ? b * N + row : 0) * 4, ok);
    }
  } else {
    const u8* ql = reinterpret_cast<const u8*>(seg[0]);
    const u8* qh = reinterpret_cast<const u8*>(seg[1]);
    const u8* sc = reinterpret_cast<const u8*>(seg[2]);
    const u8* dd = reinterpret_cast<const u8*>(seg[3]);
    for (int i = tid; i < 128 * 4; i += 128) {
      const int r = i >> 2, part = i & 3, row = row0 + r;
      const bool ok = row < N;
      cp_async16(st + r * 80 + 16 * part, ql + ((ok ? b * N + row : 0) * 128 + 64 * hf + 16 * part), ok);
    }
    for (int i = tid; i < 128 * 2; i += 128) {
      const int r = i >> 1, part = i & 1, row = row0 + r;
      const bool ok = row < N;
      cp_async16(st + 128 * 80 + r * 48 + 16 * part, qh + ((ok ? b * N + row : 0) * 64 + 32 * hf + 16 * part), ok);
    }
    {
      const int r = tid, row = row0 + r;
      const bool ok = row < N;
      cp_async8(st + 128 * 128 + r * 8, sc + (ok ? b * N + row : 0) * 16 + 8 * hf, ok);
    }
    if (tid < 64) {
      const int r = 2 * tid, row = row0 + r;
      const bool ok = row < N;            // rows come in pairs (N even)
      cp_async4(st + 128 * 136 + r * 2, dd + (ok ? b * N + row : 0) * 2, ok);
    }
  }
  half* sx = reinterpret_cast<half*>(st + StageGeo<QT>::W);
  for (int i = tid; i < NT * 8 * 16; i += 128) {
    const int t = i >> 4, part = i & 15;
    const bool ok = t < T;
    cp_async16(sx + t * XP_STRIDE + 8 * part, xp + ((ok ? (i64)t * ldx : 0) + 256 * b + 128 * hf + 8 * part), ok);
  }
}

template <int QT, int NT>
__device__ __forceinline__ void stage_compute(const unsigned char* st, float (&acc)[2][NT][4], int hf) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const half* sx = reinterpret_cast<const half*>(st + StageGeo<QT>::W);
  if (QT == 12) {
    half2 ra[2][2][2], rm[2][2][2];          // [m-tile][row r0/r1][jj]
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 32 + i * 16 + g + 8 * rr;
        const float2 dd = __half22float2(*reinterpret_cast<const half2*>(st + 128 * 88 + r * 4));
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const u32 w = *reinterpret_cast<const u32*>(st + 128 * 80 + r * 8 + 4 * jj);
          ra[i][rr][jj] = __floats2half2_rn(dd.x * (float)(w & 0xff), dd.x * (float)((w >> 8) & 0xff));
          rm[i][rr][jj] = __hneg2(__floats2half2_rn(dd.y * (float)((w >> 16) & 0xff), dd.y * (float)(w >> 24)));
        }
      }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jj = q >> 1;
      uint4 xb[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n)
        xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 2 * (16 * q + 4 * c));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r0 = warp * 32 + i * 16 + g;
        const u32 v0 = *reinterpret_cast<const u32*>(st + r0 * 80 + 16 * q + 4 * c);
        const u32 v1 = *reinterpret_cast<const u32*>(st + (r0 + 8) * 80 + 16 * q + 4 * c);
        u32 wa[4], wb[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          wa[k] = h2u(__hfma2(nib2h(v0 >> (8 * k)), ra[i][0][jj], rm[i][0][jj]));
          wb[k] = h2u(__hfma2(nib2h(v1 >> (8 * k)), ra[i][1][jj], rm[i][1][jj]));
        }
        const u32 A1[4] = {wa[0], wb[0], wa[1], wb[1]};
        const u32 A2[4] = {wa[2], wb[2], wa[3], wb[3]};
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B1[2] = {xb[n].x, xb[n].y}; mma_nv(acc[i][n], A1, B1); }
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }
      }
    }
  } else {
    const int shl = 2 * (c & 1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint4 xb[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n)
        xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 2 * (16 * q + 4 * c));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        u32 w[2][4];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 32 + i * 16 + g + 8 * rr;
          const u32 v = *reinterpret_cast<const u32*>(st + r * 80 + 16 * q + 4 * c);
          const u32 hb = *reinterpret_cast<const u32*>(st + 128 * 80 + r * 48 + 8 * q + 4 * (c >> 1));
          const float d = __half2float(*reinterpret_cast<const half*>(st + 128 * 136 + r * 2));
          const i8* scr = reinterpret_cast<const i8*>(st + 128 * 128 + r * 8);
          const half2 s = __floats2half2_rn(d * (float)scr[2 * q], d * (float)scr[2 * q + 1]);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const u32 byte = (v >> (8 * k)) & 0xffu, hk = (hb >> (8 * k)) & 0xffu;
            const u32 lo = (byte & 15u) | (((hk >> shl) & 3u) << 4);
            const u32 hi = (byte >> 4) | (((hk >> (shl + 4)) & 3u) << 4);
            w[rr][k] = h2u(__hmul2(__hsub2(u2h(lo | (hi << 16) | 0x64006400u), u2h(0x64206420u)), s));
          }
        }
        const u32 A1[4] = {w[0][0], w[1][0], w[0][1], w[1][1]};
        const u32 A2[4] = {w[0][2], w[1][2], w[0][3], w[1][3]};
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B1[2] = {xb[n].x, xb[n].y}; mma_nv(acc[i][n], A1, B1); }
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }
      }
    }
  }
}

template <int QT, int NT>
__device__ __forceinline__ void bgemm2_body(const i64* __restrict__ table, int nseg, int S, int nb,
    const half* __restrict__ xp, int T, int ldx, float* __restrict__ ws, int ws_ld) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int STAGE = StageGeo<QT>::W + NT * 8 * XP_STRIDE * 2;
  __shared__ i64 stab[BSEG * BSEG_FIELDS];
  for (int i = threadIdx.x; i < nseg * BSEG_FIELDS; i += blockDim.x) stab[i] = table[i];
  __syncthreads();
  const int u = blockIdx.x;
  int s = 0;
  while (s + 1 < nseg && u >= (int)stab[(s + 1) * BSEG_FIELDS + 8]) ++s;
  const i64* seg = stab + s * BSEG_FIELDS;
  const int N = (int)seg[6];
  const int ul = u - (int)seg[8], rt = ul / S, ks = ul - rt * S;
  const int row0 = rt * 128;
  const int kb0 = (int)((i64)ks * nb / S), kb1 = (int)((i64)(ks + 1) * nb / S);
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  const int steps = 2 * (kb1 - kb0);
  if (steps > 0) {
    stage_load<QT, NT>(smem, seg, N, kb0, 0, row0, xp, T, ldx);
    cp_commit();
    for (int it = 0; it < steps; ++it) {
      if (it + 1 < steps) {
        const int nx = it + 1;
        stage_load<QT, NT>(smem + (nx & 1) * STAGE, seg, N, kb0 + (nx >> 1), nx & 1, row0, xp, T, ldx);
        cp_commit();
        cp_wait1();
      } else {
        cp_wait0();
      }
      __syncthreads();
      stage_compute<QT, NT>(smem + (it & 1) * STAGE, acc, it & 1);
      __syncthreads();
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
        if (row < N && t < T) {
          if (S == 1) {
            float* o = reinterpret_cast<float*>(seg[4]) + (i64)t * seg[5] + row;
            *o = (seg[7] ? *o : 0.f) + acc[i][n][e];
          } else {
            ws[((i64)ks * 64 + t) * ws_ld + seg[9] + row] = acc[i][n][e];
          }
        }
      }
}

#define BGEMM2_ENTRY(QT, NT) \
extern "C" __global__ void __launch_bounds__(128) bgemm2_q##QT##_n##NT(const i64* table, int nseg, int S, int nb, \
    const half* xp, int T, int ldx, float* ws, int ws_ld) { bgemm2_body<QT, NT>(table, nseg, S, nb, xp, T, ldx, ws, ws_ld); }
#define BGEMM2_NT(QT) BGEMM2_ENTRY(QT, 1) BGEMM2_ENTRY(QT, 2) BGEMM2_ENTRY(QT, 3) BGEMM2_ENTRY(QT, 4) \
  BGEMM2_ENTRY(QT, 5) BGEMM2_ENTRY(QT, 6) BGEMM2_ENTRY(QT, 7) BGEMM2_ENTRY(QT, 8)
BGEMM2_NT(12)
BGEMM2_NT(14)

// split-K reduction: out[t][row] (+)= sum_ks ws[ks][t][ws_row + row], ks in order.  grid = (ceil(total/256), T)
extern "C" __global__ void __launch_bounds__(256) bgemm_reduce(const i64* __restrict__ table, int nseg, int S,
    const float* __restrict__ ws, int ws_ld, int total_rows) {
  const int t = blockIdx.y, gr = blockIdx.x * blockDim.x + threadIdx.x;
  if (gr >= total_rows) return;
  int s = 0;
  while (s + 1 < nseg && gr >= (int)table[(s + 1) * BSEG_FIELDS + 9]) ++s;
  const i64* seg = table + s * BSEG_FIELDS;
  const int row = gr - (int)seg[9];
  float v = 0.f;
  for (int ks = 0; ks < S; ++ks) v += ws[((i64)ks * 64 + t) * ws_ld + gr];
  float* o = reinterpret_cast<float*>(seg[4]) + (i64)t * seg[5] + row;
  *o = (seg[7] ? *o : 0.f) + v;
}

// ------------------------------------------------------------------ v3: lop3 dequant, 8-warp Q4R tiles
// XP2 activation order: per 4-byte quad u of a super-block (bytes 4u..4u+3 = B0..B3), 8 halves
//   [lo B0, lo B2, lo B1, lo B3, hi B0, hi B2, hi B1, hi B3]   (lo/hi = the byte's low / high nibble weight)
// so that one lop3 turns a 32-bit word of weight bytes into the half2 an MMA register holds:
//   lop3(v, 0x000F000F, 0x64006400) = (1024 + lo B0, 1024 + lo B2),   ... 0x00F000F0 -> (1024 + 16 hi B0, ...)
__device__ __forceinline__ u32 lop3_or(u32 a, u32 b, u32 c) {   // (a & b) | c
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
template <int QT> struct Geo3;
template <> struct Geo3<12> { static constexpr int ROWS = 256, W = 256 * 80 + 256 * 8 + 256 * 4; };
template <> struct Geo3<14> {   // 6 warps; qh rows 40 B (10 words: conflict-free for the 2 words a row reads)
  static constexpr int ROWS = 192, QH = 40, OQH = 192 * 80, OSC = OQH + 192 * 40, OD = OSC + 192 * 8,
                       W = OD + 192 * 2; };

template <int QT, int NT>
__device__ __forceinline__ void stage_load3(unsigned char* st, const i64* seg, int N, i64 b, int hf, int row0,
    const half* __restrict__ xp, int T, int ldx) {
  constexpr int R = Geo3<QT>::ROWS, NTH = R;          // one thread per row: 4 warps per 128 rows
  const int tid = threadIdx.x;
  if (QT == 12) {
    const u8* qs = reinterpret_cast<const u8*>(seg[0]);
    const u8* sm = reinterpret_cast<const u8*>(seg[1]);
    const u8* dm = reinterpret_cast<const u8*>(seg[2]);
    for (int i = tid; i < R * 4; i += NTH) {
      const int r = i >> 2, part = i & 3, row = row0 + r;
      const bool ok = row < N;
      cp_async16(st + r * 80 + 16 * part, qs + ((ok ? b * N + row : 0) * 128 + 64 * hf + 16 * part), ok);
    }
    {
      const int r = tid, row = row0 + r;
      const bool ok = row < N;
      cp_async8(st + R * 80 + r * 8, sm + (ok ? b * N + row : 0) * 16 + 8 * hf, ok);
      cp_async4(st + R * 88 + r * 4, dm + (ok ? b * N + row : 0) * 4, ok);
    }
  } else {
    const u8* ql = reinterpret_cast<const u8*>(seg[0]);
    const u8* qh = reinterpret_cast<const u8*>(seg[1]);
    const u8* sc = reinterpret_cast<const u8*>(seg[2]);
    const u8* dd = reinterpret_cast<const u8*>(seg[3]);
    for (int i = tid; i < R * 4; i += NTH) {
      const int r = i >> 2, part = i & 3, row = row0 + r;
      const bool ok = row < N;
      cp_async16(st + r * 80 + 16 * part, ql + ((ok ? b * N + row : 0) * 128 + 64 * hf + 16 * part), ok);
    }
    for (int i = tid; i < R * 2; i += NTH) {
      const int r = i >> 1, part = i & 1, row = row0 + r;
      const bool ok = row < N;
      cp_async8(st + Geo3<14>::OQH + r * Geo3<14>::QH + 16 * part, qh + ((ok ? b * N + row : 0) * 64 + 32 * hf + 16 * part), ok);
      cp_async8(st + Geo3<14>::OQH + r * Geo3<14>::QH + 16 * part + 8, qh + ((ok ? b * N + row : 0) * 64 + 32 * hf + 16 * part + 8), ok);
    }
    {
      const int r = tid, row = row0 + r;
      const bool ok = row < N;
      cp_async8(st + Geo3<14>::OSC + r * 8, sc + (ok ? b * N + row : 0) * 16 + 8 * hf, ok);
    }
    if (tid < R / 2) {
      const int r = 2 * tid, row = row0 + r;
      const bool ok = row < N;
      cp_async4(st + Geo3<14>::OD + r * 2, dd + (ok ? b * N + row : 0) * 2, ok);
    }
  }
  half* sx = reinterpret_cast<half*>(st + Geo3<QT>::W);
  for (int i = tid; i < NT * 8 * 16; i += NTH) {
    const int t = i >> 4, part = i & 15;
    const bool ok = t < T;
    cp_async16(sx + t * XP_STRIDE + 8 * part, xp + ((ok ? (i64)t * ldx : 0) + 256 * b + 128 * hf + 8 * part), ok);
  }
}

template <int QT, int NT>
__device__ __forceinline__ void stage_compute3(const unsigned char* st, float (&acc)[2][NT][4]) {
  constexpr int R = Geo3<QT>::ROWS;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const half* sx = reinterpret_cast<const half*>(st + Geo3<QT>::W);
  const half2 k1024 = u2h(0x64006400u);
  if (QT == 12) {
    half2 ra[2][2][2], rh[2][2][2], rm[2][2][2], rn[2][2][2];   // [m-tile][row][jj]: a_lo, a_hi/16, -m_lo, -m_hi
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 32 + i * 16 + g + 8 * rr;
        const float2 dd = __half22float2(*reinterpret_cast<const half2*>(st + R * 88 + r * 4));
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const u32 w = *reinterpret_cast<const u32*>(st + R * 80 + r * 8 + 4 * jj);
          ra[i][rr][jj] = __float2half2_rn(dd.x * (float)(w & 0xff));
          rh[i][rr][jj] = __float2half2_rn(dd.x * (float)((w >> 8) & 0xff) * 0.0625f);
          rm[i][rr][jj] = __float2half2_rn(-dd.y * (float)((w >> 16) & 0xff));
          rn[i][rr][jj] = __float2half2_rn(-dd.y * (float)(w >> 24));
        }
      }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jj = q >> 1;
      uint4 xb[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n)
        xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 8 * (4 * q + c));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        u32 lo[2][2], hi[2][2];    // [row][P0/P2 or P1/P3]
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 32 + i * 16 + g + 8 * rr;
          const u32 v = *reinterpret_cast<const u32*>(st + r * 80 + 16 * q + 4 * c), v8 = v >> 8;
          lo[rr][0] = h2u(__hfma2(__hsub2(u2h(lop3_or(v, 0x000F000Fu, 0x64006400u)), k1024), ra[i][rr][jj], rm[i][rr][jj]));
          lo[rr][1] = h2u(__hfma2(__hsub2(u2h(lop3_or(v8, 0x000F000Fu, 0x64006400u)), k1024), ra[i][rr][jj], rm[i][rr][jj]));
          hi[rr][0] = h2u(__hfma2(__hsub2(u2h(lop3_or(v, 0x00F000F0u, 0x64006400u)), k1024), rh[i][rr][jj], rn[i][rr][jj]));
          hi[rr][1] = h2u(__hfma2(__hsub2(u2h(lop3_or(v8, 0x00F000F0u, 0x64006400u)), k1024), rh[i][rr][jj], rn[i][rr][jj]));
        }
        const u32 A1[4] = {lo[0][0], lo[1][0], lo[0][1], lo[1][1]};
        const u32 A2[4] = {hi[0][0], hi[1][0], hi[0][1], hi[1][1]};
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B1[2] = {xb[n].x, xb[n].y}; mma_nv(acc[i][n], A1, B1); }
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }
      }
    }
  } else {
    const int shl = 2 * (c & 1);
    const half2 k1056 = u2h(0x64206420u), k1536 = u2h(0x66006600u);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint4 xb[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n)
        xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 8 * (4 * q + c));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        u32 lo[2][2], hi[2][2];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 32 + i * 16 + g + 8 * rr;
          const u32 v = *reinterpret_cast<const u32*>(st + r * 80 + 16 * q + 4 * c), v8 = v >> 8;
          const u32 hb = *reinterpret_cast<const u32*>(st + Geo3<14>::OQH + r * Geo3<14>::QH + 8 * q + 4 * (c >> 1)),
                    hb8 = hb >> 8;
          const float d = __half2float(*reinterpret_cast<const half*>(st + Geo3<14>::OD + r * 2));
          const i8* scr = reinterpret_cast<const i8*>(st + Geo3<14>::OSC + r * 8);
          const half2 sl = __float2half2_rn(d * (float)scr[2 * q]);
          const half2 sh = __float2half2_rn(d * (float)scr[2 * q + 1] * 0.0625f);
          const u32 l0 = lop3_or(v, 0x000F000Fu, 0x64006400u) | (((hb >> shl) & 0x00030003u) << 4);
          const u32 l1 = lop3_or(v8, 0x000F000Fu, 0x64006400u) | (((hb8 >> shl) & 0x00030003u) << 4);
          const u32 h0 = lop3_or(v, 0x00F000F0u, 0x64006400u) | (((hb >> (shl + 4)) & 0x00030003u) << 8);
          const u32 h1 = lop3_or(v8, 0x00F000F0u, 0x64006400u) | (((hb8 >> (shl + 4)) & 0x00030003u) << 8);
          lo[rr][0] = h2u(__hmul2(__hsub2(u2h(l0), k1056), sl));
          lo[rr][1] = h2u(__hmul2(__hsub2(u2h(l1), k1056), sl));
          hi[rr][0] = h2u(__hmul2(__hsub2(u2h(h0), k1536), sh));
          hi[rr][1] = h2u(__hmul2(__hsub2(u2h(h1), k1536), sh));
        }
        const u32 A1[4] = {lo[0][0], lo[1][0], lo[0][1], lo[1][1]};
        const u32 A2[4] = {hi[0][0], hi[1][0], hi[0][1], hi[1][1]};
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B1[2] = {xb[n].x, xb[n].y}; mma_nv(acc[i][n], A1, B1); }
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }
      }
    }
  }
}

template <int QT, int NT>
__device__ __forceinline__ void bgemm3_body(const i64* __restrict__ table, int nseg, int S, int nb,
    const half* __restrict__ xp, int T, int ldx, float* __restrict__ ws, int ws_ld) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int R = Geo3<QT>::ROWS;
  constexpr int STAGE = Geo3<QT>::W + NT * 8 * XP_STRIDE * 2;
  __shared__ i64 stab[BSEG * BSEG_FIELDS];
  for (int i = threadIdx.x; i < nseg * BSEG_FIELDS; i += blockDim.x) stab[i] = table[i];
  __syncthreads();
  const int u = blockIdx.x;
  int s = 0;
  while (s + 1 < nseg && u >= (int)stab[(s + 1) * BSEG_FIELDS + 8]) ++s;
  const i64* seg = stab + s * BSEG_FIELDS;
  const int N = (int)seg[6];
  const int ul = u - (int)seg[8], rt = ul / S, ks = ul - rt * S;
  const int row0 = rt * R;
  const int kb0 = (int)((i64)ks * nb / S), kb1 = (int)((i64)(ks + 1) * nb / S);
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  const int steps = 2 * (kb1 - kb0);
  if (steps > 0) {
    stage_load3<QT, NT>(smem, seg, N, kb0, 0, row0, xp, T, ldx);
    cp_commit();
    for (int it = 0; it < steps; ++it) {
      if (it + 1 < steps) {
        const int nx = it + 1;
        stage_load3<QT, NT>(smem + (nx & 1) * STAGE, seg, N, kb0 + (nx >> 1), nx & 1, row0, xp, T, ldx);
        cp_commit();
        cp_wait1();
      } else {
        cp_wait0();
      }
      __syncthreads();
      stage_compute3<QT, NT>(smem + (it & 1) * STAGE, acc);
      __syncthreads();
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
        if (row < N && t < T) {
          if (S == 1) {
            float* o = reinterpret_cast<float*>(seg[4]) + (i64)t * seg[5] + row;
            *o = (seg[7] ? *o : 0.f) + acc[i][n][e];
          } else {
            ws[((i64)ks * 64 + t) * ws_ld + seg[9] + row] = acc[i][n][e];
          }
        }
      }
}

#define BGEMM3_ENTRY(QT, NT) \
extern "C" __global__ void __launch_bounds__(Geo3<QT>::ROWS) bgemm3_q##QT##_n##NT(const i64* table, int nseg, int S, \
    int nb, const half* xp, int T, int ldx, float* ws, int ws_ld) { \
  bgemm3_body<QT, NT>(table, nseg, S, nb, xp, T, ldx, ws, ws_ld); }
#define BGEMM3_NT(QT) BGEMM3_ENTRY(QT, 1) BGEMM3_ENTRY(QT, 2) BGEMM3_ENTRY(QT, 3) BGEMM3_ENTRY(QT, 4) \
  BGEMM3_ENTRY(QT, 5) BGEMM3_ENTRY(QT, 6) BGEMM3_ENTRY(QT, 7) BGEMM3_ENTRY(QT, 8)
BGEMM3_NT(12)
BGEMM3_NT(14)

// ------------------------------------------------------------------ v4: the v3 tiles with a leaner pipeline
// One __syncthreads per half super-block instead of two (the buffer a step refills is the one every warp
// finished multiplying before that barrier), and each thread's cp.async sources / destinations computed
// once per CTA: a stage only adds its super-block offset.  Same arithmetic as v3, so the same bits.
__device__ __forceinline__ void cpa16(u32 s, const void* g, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(n));
}
__device__ __forceinline__ void cpa8(u32 s, const void* g, int n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s), "l"(g), "r"(n));
}
__device__ __forceinline__ void cpa4(u32 s, const void* g, int n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(g), "r"(n));
}

template <int QT, int NT> struct Loader4 {
  static constexpr int R = Geo3<QT>::ROWS, NTH = R, NX = (NT * 128 + NTH - 1) / NTH;
  static constexpr int NQ = R * 4 / NTH;                     // 16-byte weight chunks per thread (4)
  const u8* q[NQ];  int nq[NQ];  u32 dq0;
  const u8* h[2];   int nh[2];   u32 dh0;                    // Q6R qh: two 16-byte pieces per thread
  const u8* s;      int ns;      u32 ds;                     // Q4R sm / Q6R sc: 8 bytes
  const u8* d;      int nd;      u32 dd;                     // Q4R dm (4 B) / Q6R d (4 B = 2 rows)
  const half* x[NX]; int nx[NX]; u32 dx[NX];
  i64 sq, sh, ss, sd;                                        // bytes per super-block of each part

  __device__ __forceinline__ Loader4(const i64* seg, int N, int row0, const half* xp, int T, int ldx) {
    const int tid = threadIdx.x;
    const u8* p0 = reinterpret_cast<const u8*>(seg[0]);
    sq = (i64)N * 128;
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
      const int r = (tid >> 2) + k * (NTH / 4), row = row0 + r, part = tid & 3;
      const bool ok = row < N;
      q[k] = p0 + (i64)(ok ? row : row0) * 128 + 16 * part;
      nq[k] = ok ? 16 : 0;
      if (k == 0) dq0 = r * 80 + 16 * part;
    }
    if (QT == 12) {
      const u8* sm = reinterpret_cast<const u8*>(seg[1]);
      const u8* dm = reinterpret_cast<const u8*>(seg[2]);
      const int row = row0 + tid;
      const bool ok = row < N;
      s = sm + (i64)(ok ? row : row0) * 16; ns = ok ? 8 : 0; ds = R * 80 + tid * 8;
      d = dm + (i64)(ok ? row : row0) * 4;  nd = ok ? 4 : 0; dd = R * 88 + tid * 4;
      ss = (i64)N * 16; sd = (i64)N * 4;
    } else {
      const u8* qh = reinterpret_cast<const u8*>(seg[1]);
      const u8* sc = reinterpret_cast<const u8*>(seg[2]);
      const u8* d6 = reinterpret_cast<const u8*>(seg[3]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int r = (tid >> 1) + k * (NTH / 2), row = row0 + r, part = tid & 1;
        const bool ok = row < N;
        h[k] = qh + (i64)(ok ? row : row0) * 64 + 16 * part;
        nh[k] = ok ? 8 : 0;
        if (k == 0) dh0 = Geo3<14>::OQH + r * Geo3<14>::QH + 16 * part;
      }
      const int row = row0 + tid;
      const bool ok = row < N;
      s = sc + (i64)(ok ? row : row0) * 16; ns = ok ? 8 : 0; ds = Geo3<14>::OSC + tid * 8;
      const int r2 = 2 * tid, row2 = row0 + r2;
      const bool ok2 = tid < R / 2 && row2 < N;
      d = d6 + (i64)(ok2 ? row2 : row0) * 2; nd = ok2 ? 4 : 0; dd = Geo3<14>::OD + r2 * 2;
      sh = (i64)N * 64; ss = (i64)N * 16; sd = (i64)N * 2;
    }
#pragma unroll
    for (int k = 0; k < NX; ++k) {
      const int i = tid + k * NTH, tt = i >> 4, part = i & 15;
      const bool in = i < NT * 128, ok = in && tt < T;
      x[k] = xp + (i64)(ok ? tt : 0) * ldx + 8 * part;
      nx[k] = in ? (ok ? 16 : 0) : -1;
      dx[k] = Geo3<QT>::W + 2 * (tt * XP_STRIDE + 8 * part);
    }
  }

  __device__ __forceinline__ void issue(unsigned char* st, i64 b, int hf) const {
    const u32 base = (u32)__cvta_generic_to_shared(st);
    const i64 oq = b * sq + 64 * hf;
#pragma unroll
    for (int k = 0; k < NQ; ++k) cpa16(base + dq0 + k * (NTH / 4) * 80, q[k] + oq, nq[k]);
    if (QT == 12) {
      cpa8(base + ds, s + b * ss + 8 * hf, ns);
      cpa4(base + dd, d + b * sd, nd);
    } else {
      const i64 oh = b * sh + 32 * hf;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const u32 dst = base + dh0 + k * (NTH / 2) * Geo3<14>::QH;
        cpa8(dst, h[k] + oh, nh[k]);
        cpa8(dst + 8, h[k] + oh + 8, nh[k]);
      }
      cpa8(base + ds, s + b * ss + 8 * hf, ns);
      if (threadIdx.x < R / 2) cpa4(base + dd, d + b * sd, nd);
    }
    const int ox = 256 * (int)b + 128 * hf;
#pragma unroll
    for (int k = 0; k < NX; ++k)
      if (nx[k] >= 0) cpa16(base + dx[k], x[k] + ox, nx[k]);
  }
};

template <int QT, int NT>
__device__ __forceinline__ void bgemm4_body(const i64* __restrict__ table, int nseg, int S, int nb,
    const half* __restrict__ xp, int T, int ldx, float* __restrict__ ws, int ws_ld) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int R = Geo3<QT>::ROWS;
  constexpr int STAGE = Geo3<QT>::W + NT * 8 * XP_STRIDE * 2;
  __shared__ i64 stab[BSEG * BSEG_FIELDS];
  for (int i = threadIdx.x; i < nseg * BSEG_FIELDS; i += blockDim.x) stab[i] = table[i];
  __syncthreads();
  const int u = blockIdx.x;
  int s = 0;
  while (s + 1 < nseg && u >= (int)stab[(s + 1) * BSEG_FIELDS + 8]) ++s;
  const i64* seg = stab + s * BSEG_FIELDS;
  const int N = (int)seg[6];
  const int ul = u - (int)seg[8], rt = ul / S, ks = ul - rt * S;
  const int row0 = rt * R;
  const int kb0 = (int)((i64)ks * nb / S), kb1 = (int)((i64)(ks + 1) * nb / S);
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  const int steps = 2 * (kb1 - kb0);
  if (steps > 0) {
    const Loader4<QT, NT> ld(seg, N, row0, xp, T, ldx);
    ld.issue(smem, kb0, 0);
    cp_commit();
    for (int it = 0; it < steps; ++it) {
      cp_wait0();
      __syncthreads();      // stage it is in for every thread; every warp is done with stage it - 1
      if (it + 1 < steps) {
        const int nx = it + 1;
        ld.issue(smem + (nx & 1) * STAGE, kb0 + (nx >> 1), nx & 1);
        cp_commit();
      }
      stage_compute3<QT, NT>(smem + (it & 1) * STAGE, acc);
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
        if (row < N && t < T) {
          if (S == 1) {
            float* o = reinterpret_cast<float*>(seg[4]) + (i64)t * seg[5] + row;
            *o = (seg[7] ? *o : 0.f) + acc[i][n][e];
          } else {
            ws[((i64)ks * 64 + t) * ws_ld + seg[9] + row] = acc[i][n][e];
          }
        }
      }
}

#define BGEMM4_ENTRY(QT, NT) \
extern "C" __global__ void __launch_bounds__(Geo3<QT>::ROWS) bgemm4_q##QT##_n##NT(const i64* table, int nseg, int S, \
    int nb, const half* xp, int T, int ldx, float* ws, int ws_ld) { \
  bgemm4_body<QT, NT>(table, nseg, S, nb, xp, T, ldx, ws, ws_ld); }
#define BGEMM4_NT(QT) BGEMM4_ENTRY(QT, 1) BGEMM4_ENTRY(QT, 2) BGEMM4_ENTRY(QT, 3) BGEMM4_ENTRY(QT, 4) \
  BGEMM4_ENTRY(QT, 5) BGEMM4_ENTRY(QT, 6) BGEMM4_ENTRY(QT, 7) BGEMM4_ENTRY(QT, 8)
BGEMM4_NT(12)
BGEMM4_NT(14)

// ------------------------------------------------------------------ v5: the v3 tiles, scheduled for the tensor pipe
// Profiling v3 (Nsight Compute): tensor pipe 67% (Q4R) / 45% (Q6R) busy, warps waiting on each other in lock-step:
// after every barrier all warps ran ~140 instructions of scale conversion (I2F / F2F on the slow conversion
// unit) and the branchy loader before their first MMA.  v5 keeps the arithmetic and the bits of v3 but
//  * computes the fp16 scales with half2 math right where they are used: (1024 + byte) via PRMT, one HFMA2 to
//    the exact integer (or /16), one HMUL2 by d - the single rounding of the exact product that the float path
//    (d * sc in fp32, then __float2half2_rn) also gives, so the same fp16 scale;
//  * issues the next stage's cp.async in three branch-free pieces between the first MMA groups of a stage;
//  * stores full tiles without per-element bounds checks.
__device__ __forceinline__ u32 prmt5(u32 a, u32 b, u32 s) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void cpa16p(u32 s, const void* g, int n, bool p) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               :: "r"(s), "l"(g), "r"(n), "r"((int)p));
}
__device__ __forceinline__ void cpa4p(u32 s, const void* g, int n, bool p) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.ca.shared.global [%0], [%1], 4, %2;\n}\n"
               :: "r"(s), "l"(g), "r"(n), "r"((int)p));
}
// Q4R: sm word w = (sc_lo, sc_hi, m_lo, m_hi) of one row and 64-weight pair, dm = (d, dmin) ->
// ra = d*sc_lo, rh = d*sc_hi/16, rm = -dmin*m_lo, rn = -dmin*m_hi (broadcast half2)
__device__ __forceinline__ void q4_scales5(u32 w, u32 dm, half2& ra, half2& rh, half2& rm, half2& rn) {
  const half2 s = __hfma2(u2h(prmt5(w, 0x64006400u, 0x7150u)), u2h(0x2C003C00u), u2h(0xD400E400u));
  const half2 m = __hsub2(u2h(prmt5(w, 0x64006400u, 0x7352u)), u2h(0x64006400u));
  const half2 d2 = u2h(prmt5(dm, dm, 0x1010u)), n2 = u2h(prmt5(dm, dm, 0x3232u) ^ 0x80008000u);
  const half2 a = __hmul2(d2, s), mm = __hmul2(n2, m);
  ra = __low2half2(a); rh = __high2half2(a); rm = __low2half2(mm); rn = __high2half2(mm);
}
// Q6R: two signed scale bytes in the low half of w (sel 0x7150) or the high half (0x7352), d2 = (d, d) ->
// sl = d*sc0, sh = d*sc1/16
__device__ __forceinline__ void q6_scales5(u32 w, u32 sel, half2 d2, half2& sl, half2& sh) {
  const half2 s = __hfma2(u2h(prmt5(w, 0x64006400u, sel) ^ 0x00800080u), u2h(0x2C003C00u), u2h(0xD480E480u));
  const half2 a = __hmul2(d2, s);
  sl = __low2half2(a); sh = __high2half2(a);
}

template <int QT, int NT> struct Loader5 {
  static constexpr int R = Geo3<QT>::ROWS, NTH = R, NX = (NT * 128 + NTH - 1) / NTH;
  static constexpr int NQ = R * 4 / NTH;
  const u8* q[NQ];  int nq[NQ];  u32 dq0;
  const u8* h[2];   int nh[2];   u32 dh0;
  const u8* s;      int ns;      u32 ds;
  const u8* d;      int nd;      u32 dd;  bool pd;
  const half* x[NX]; int nx[NX]; u32 dx[NX]; bool px[NX];
  i64 sq, sh, ss, sd;

  __device__ __forceinline__ Loader5(const i64* seg, int N, int row0, const half* xp, int T, int ldx) {
    const int tid = threadIdx.x;
    const u8* p0 = reinterpret_cast<const u8*>(seg[0]);
    sq = (i64)N * 128;
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
      const int r = (tid >> 2) + k * (NTH / 4), row = row0 + r, part = tid & 3;
      const bool ok = row < N;
      q[k] = p0 + (i64)(ok ? row : row0) * 128 + 16 * part;
      nq[k] = ok ? 16 : 0;
      if (k == 0) dq0 = r * 80 + 16 * part;
    }
    if (QT == 12) {
      const u8* sm = reinterpret_cast<const u8*>(seg[1]);
      const u8* dm = reinterpret_cast<const u8*>(seg[2]);
      const int row = row0 + tid;
      const bool ok = row < N;
      s = sm + (i64)(ok ? row : row0) * 16; ns = ok ? 8 : 0; ds = R * 80 + tid * 8;
      d = dm + (i64)(ok ? row : row0) * 4;  nd = ok ? 4 : 0; dd = R * 88 + tid * 4; pd = true;
      ss = (i64)N * 16; sd = (i64)N * 4;
    } else {
      const u8* qh = reinterpret_cast<const u8*>(seg[1]);
      const u8* sc = reinterpret_cast<const u8*>(seg[2]);
      const u8* d6 = reinterpret_cast<const u8*>(seg[3]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int r = (tid >> 1) + k * (NTH / 2), row = row0 + r, part = tid & 1;
        const bool ok = row < N;
        h[k] = qh + (i64)(ok ? row : row0) * 64 + 16 * part;
        nh[k] = ok ? 8 : 0;
        if (k == 0) dh0 = Geo3<14>::OQH + r * Geo3<14>::QH + 16 * part;
      }
      const int row = row0 + tid;
      const bool ok = row < N;
      s = sc + (i64)(ok ? row : row0) * 16; ns = ok ? 8 : 0; ds = Geo3<14>::OSC + tid * 8;
      const int r2 = 2 * tid, row2 = row0 + r2;
      const bool ok2 = tid < R / 2 && row2 < N;
      d = d6 + (i64)(ok2 ? row2 : row0) * 2; nd = ok2 ? 4 : 0; dd = Geo3<14>::OD + (tid < R / 2 ? r2 : 0) * 2;
      pd = tid < R / 2;
      sh = (i64)N * 64; ss = (i64)N * 16; sd = (i64)N * 2;
    }
#pragma unroll
    for (int k = 0; k < NX; ++k) {
      const int i = tid + k * NTH, tt = i >> 4, part = i & 15;
      const bool in = i < NT * 128, ok = in && tt < T;
      x[k] = xp + (i64)(ok ? tt : 0) * ldx + 8 * part;
      nx[k] = ok ? 16 : 0;
      px[k] = in;
      dx[k] = Geo3<QT>::W + 2 * ((in ? tt : 0) * XP_STRIDE + 8 * part);
    }
  }
  // piece 0: weight bytes; 1: scales (+ Q6R high bits); 2: activations
  __device__ __forceinline__ void piece0(u32 base, i64 b, int hf) const {
    const i64 oq = b * sq + 64 * hf;
#pragma unroll
    for (int k = 0; k < NQ; ++k) cpa16(base + dq0 + k * (NTH / 4) * 80, q[k] + oq, nq[k]);
  }
  __device__ __forceinline__ void piece1(u32 base, i64 b, int hf) const {
    if (QT == 12) {
      cpa8(base + ds, s + b * ss + 8 * hf, ns);
      cpa4(base + dd, d + b * sd, nd);
    } else {
      const i64 oh = b * sh + 32 * hf;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const u32 dst = base + dh0 + k * (NTH / 2) * Geo3<14>::QH;
        cpa8(dst, h[k] + oh, nh[k]);
        cpa8(dst + 8, h[k] + oh + 8, nh[k]);
      }
      cpa8(base + ds, s + b * ss + 8 * hf, ns);
      cpa4p(base + dd, d + b * sd, nd, pd);
    }
  }
  __device__ __forceinline__ void piece2(u32 base, i64 b, int hf) const {
    const int ox = 256 * (int)b + 128 * hf;
#pragma unroll
    for (int k = 0; k < NX; ++k) {
      if ((k + 1) * NTH <= NT * 128) cpa16(base + dx[k], x[k] + ox, nx[k]);
      else cpa16p(base + dx[k], x[k] + ox, nx[k], px[k]);
    }
  }
};

// one half super-block: MMAs of stage `st`; between the first MMA groups, the loads of the next stage
// (`nb_base` = its shared address, `has_next` warp-uniform)
template <int QT, int NT>
__device__ __forceinline__ void stage_compute5(const unsigned char* st, float (&acc)[2][NT][4],
    const Loader5<QT, NT>& ld, bool has_next, u32 nb_base, i64 nb_b, int nb_hf) {
  constexpr int R = Geo3<QT>::ROWS;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const half* sx = reinterpret_cast<const half*>(st + Geo3<QT>::W);
  const half2 k1024 = u2h(0x64006400u);
  if (QT == 12) {
    u32 dmr[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
        dmr[i][rr] = *reinterpret_cast<const u32*>(st + R * 88 + (warp * 32 + i * 16 + g + 8 * rr) * 4);
    half2 ra[2][2], rh[2][2], rm[2][2], rn[2][2];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if ((q & 1) == 0) {
        const int jj = q >> 1;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 32 + i * 16 + g + 8 * rr;
            q4_scales5(*reinterpret_cast<const u32*>(st + R * 80 + r * 8 + 4 * jj), dmr[i][rr],
                       ra[i][rr], rh[i][rr], rm[i][rr], rn[i][rr]);
          }
      }
      uint4 xb[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n)
        xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 8 * (4 * q + c));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        u32 lo[2][2], hi[2][2];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 32 + i * 16 + g + 8 * rr;
          const u32 v = *reinterpret_cast<const u32*>(st + r * 80 + 16 * q + 4 * c), v8 = v >> 8;
          lo[rr][0] = h2u(__hfma2(__hsub2(u2h(lop3_or(v, 0x000F000Fu, 0x64006400u)), k1024), ra[i][rr], rm[i][rr]));
          lo[rr][1] = h2u(__hfma2(__hsub2(u2h(lop3_or(v8, 0x000F000Fu, 0x64006400u)), k1024), ra[i][rr], rm[i][rr]));
          hi[rr][0] = h2u(__hfma2(__hsub2(u2h(lop3_or(v, 0x00F000F0u, 0x64006400u)), k1024), rh[i][rr], rn[i][rr]));
          hi[rr][1] = h2u(__hfma2(__hsub2(u2h(lop3_or(v8, 0x00F000F0u, 0x64006400u)), k1024), rh[i][rr], rn[i][rr]));
        }
        const u32 A1[4] = {lo[0][0], lo[1][0], lo[0][1], lo[1][1]};
        const u32 A2[4] = {hi[0][0], hi[1][0], hi[0][1], hi[1][1]};
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B1[2] = {xb[n].x, xb[n].y}; mma_nv(acc[i][n], A1, B1); }
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }
        if (has_next && q == 0) {
          if (i == 0) ld.piece0(nb_base, nb_b, nb_hf);
          else ld.piece1(nb_base, nb_b, nb_hf);
        }
        if (has_next && q == 1 && i == 0) ld.piece2(nb_base, nb_b, nb_hf);
      }
    }
  } else {
    const int shl = 2 * (c & 1);
    const half2 k1056 = u2h(0x64206420u), k1536 = u2h(0x66006600u);
    half2 d2[2][2];
    uint2 scw[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 32 + i * 16 + g + 8 * rr;
        const half dh = *reinterpret_cast<const half*>(st + Geo3<14>::OD + r * 2);
        d2[i][rr] = __half2half2(dh);
        scw[i][rr] = *reinterpret_cast<const uint2*>(st + Geo3<14>::OSC + r * 8);
      }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint4 xb[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n)
        xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 8 * (4 * q + c));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        u32 lo[2][2], hi[2][2];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 32 + i * 16 + g + 8 * rr;
          const u32 v = *reinterpret_cast<const u32*>(st + r * 80 + 16 * q + 4 * c), v8 = v >> 8;
          const u32 hb = *reinterpret_cast<const u32*>(st + Geo3<14>::OQH + r * Geo3<14>::QH + 8 * q + 4 * (c >> 1)),
                    hb8 = hb >> 8;
          half2 sl, sh;
          q6_scales5(q < 2 ? scw[i][rr].x : scw[i][rr].y, (q & 1) ? 0x7352u : 0x7150u, d2[i][rr], sl, sh);
          const u32 l0 = lop3_or(v, 0x000F000Fu, 0x64006400u) | (((hb >> shl) & 0x00030003u) << 4);
          const u32 l1 = lop3_or(v8, 0x000F000Fu, 0x64006400u) | (((hb8 >> shl) & 0x00030003u) << 4);
          const u32 h0 = lop3_or(v, 0x00F000F0u, 0x64006400u) | (((hb >> (shl + 4)) & 0x00030003u) << 8);
          const u32 h1 = lop3_or(v8, 0x00F000F0u, 0x64006400u) | (((hb8 >> (shl + 4)) & 0x00030003u) << 8);
          lo[rr][0] = h2u(__hmul2(__hsub2(u2h(l0), k1056), sl));
          lo[rr][1] = h2u(__hmul2(__hsub2(u2h(l1), k1056), sl));
          hi[rr][0] = h2u(__hmul2(__hsub2(u2h(h0), k1536), sh));
          hi[rr][1] = h2u(__hmul2(__hsub2(u2h(h1), k1536), sh));
        }
        const u32 A1[4] = {lo[0][0], lo[1][0], lo[0][1], lo[1][1]};
        const u32 A2[4] = {hi[0][0], hi[1][0], hi[0][1], hi[1][1]};
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B1[2] = {xb[n].x, xb[n].y}; mma_nv(acc[i][n], A1, B1); }
#pragma unroll
        for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }
        if (has_next && q == 0) {
          if (i == 0) ld.piece0(nb_base, nb_b, nb_hf);
          else ld.piece1(nb_base, nb_b, nb_hf);
        }
        if (has_next && q == 1 && i == 0) ld.piece2(nb_base, nb_b, nb_hf);
      }
    }
  }
}

template <int QT, int NT>
__device__ __forceinline__ void bgemm5_body(const i64* __restrict__ table, int nseg, int S, int nb,
    const half* __restrict__ xp, int T, int ldx, float* __restrict__ ws, int ws_ld) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int R = Geo3<QT>::ROWS;
  constexpr int STAGE = Geo3<QT>::W + NT * 8 * XP_STRIDE * 2;
  __shared__ i64 stab[BSEG * BSEG_FIELDS];
  for (int i = threadIdx.x; i < nseg * BSEG_FIELDS; i += blockDim.x) stab[i] = table[i];
  __syncthreads();
  const int u = blockIdx.x;
  int s = 0;
  while (s + 1 < nseg && u >= (int)stab[(s + 1) * BSEG_FIELDS + 8]) ++s;
  const i64* seg = stab + s * BSEG_FIELDS;
  const int N = (int)seg[6];
  const int ul = u - (int)seg[8], rt = ul / S, ks = ul - rt * S;
  const int row0 = rt * R;
  const int kb0 = (int)((i64)ks * nb / S), kb1 = (int)((i64)(ks + 1) * nb / S);
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  const int steps = 2 * (kb1 - kb0);
  if (steps > 0) {
    const Loader5<QT, NT> ld(seg, N, row0, xp, T, ldx);
    const u32 sbase = (u32)__cvta_generic_to_shared(smem);
    ld.piece0(sbase, kb0, 0);
    ld.piece1(sbase, kb0, 0);
    ld.piece2(sbase, kb0, 0);
    cp_commit();
    for (int it = 0; it < steps; ++it) {
      cp_wait0();
      __syncthreads();      // stage it is in for every thread; every warp is done with stage it - 1
      const int nx = it + 1;
      stage_compute5<QT, NT>(smem + (it & 1) * STAGE, acc, ld, nx < steps, sbase + (nx & 1) * STAGE,
                             kb0 + (nx >> 1), nx & 1);
      cp_commit();
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const bool full = row0 + R <= N && T == NT * 8;
  if (S == 1) {
    float* out = reinterpret_cast<float*>(seg[4]);
    const i64 ldo = seg[5];
    const bool accum = seg[7] != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
          if (full || (row < N && t < T)) {
            float* o = out + (i64)t * ldo + row;
            *o = accum ? *o + acc[i][n][e] : acc[i][n][e];
          }
        }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
          if (full || (row < N && t < T)) ws[((i64)ks * 64 + t) * ws_ld + seg[9] + row] = acc[i][n][e];
        }
  }
}

#define BGEMM5_ENTRY(QT, NT) \
extern "C" __global__ void __launch_bounds__(Geo3<QT>::ROWS) bgemm5_q##QT##_n##NT(const i64* table, int nseg, int S, \
    int nb, const half* xp, int T, int ldx, float* ws, int ws_ld) { \
  bgemm5_body<QT, NT>(table, nseg, S, nb, xp, T, ldx, ws, ws_ld); }
#define BGEMM5_NT(QT) BGEMM5_ENTRY(QT, 1) BGEMM5_ENTRY(QT, 2) BGEMM5_ENTRY(QT, 3) BGEMM5_ENTRY(QT, 4) \
  BGEMM5_ENTRY(QT, 5) BGEMM5_ENTRY(QT, 6) BGEMM5_ENTRY(QT, 7) BGEMM5_ENTRY(QT, 8)
BGEMM5_NT(12)
BGEMM5_NT(14)

// ------------------------------------------------------------------ v6: Q6R in 256-row tiles (8 warps)
// v3/v5 Q6R tiles have 6 warps: two schedulers run 2 warps, two run 1, and the light ones wait at every
// barrier (tensor pipe <= 75% by construction).  256 rows fit in shared memory once the padding goes: ql rows of
// 64 B with the 16-byte chunk q of row r at q ^ ((r >> 1) & 3), qh rows of 32 B with the 8-byte unit q at
// q ^ ((r >> 2) & 1) - the 32-bit loads of a warp still hit 32 different banks.  Same arithmetic as v5.
struct Geo6 {
  static constexpr int ROWS = 256, OQH = 256 * 64, OSC = OQH + 256 * 32, OD = OSC + 256 * 8, W = OD + 256 * 2;
};

template <int NT> struct Loader6 {
  static constexpr int R = 256, NTH = 256, NX = (NT * 128 + NTH - 1) / NTH;
  const u8* q[4];  int nq[4];  u32 dq[4];
  const u8* h[4];  int nh[4];  u32 dh[4];
  const u8* s;     int ns;     u32 ds;
  const u8* d;     int nd;     u32 dd;  bool pd;
  const half* x[NX]; int nx[NX]; u32 dx[NX]; bool px[NX];
  i64 sq, sh, ss, sd;

  __device__ __forceinline__ Loader6(const i64* seg, int N, int row0, const half* xp, int T, int ldx) {
    const int tid = threadIdx.x;
    const u8* ql = reinterpret_cast<const u8*>(seg[0]);
    const u8* qh = reinterpret_cast<const u8*>(seg[1]);
    const u8* sc = reinterpret_cast<const u8*>(seg[2]);
    const u8* d6 = reinterpret_cast<const u8*>(seg[3]);
    sq = (i64)N * 128; sh = (i64)N * 64; ss = (i64)N * 16; sd = (i64)N * 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = (tid >> 2) + 64 * k, row = row0 + r, part = tid & 3;
      const bool ok = row < N;
      q[k] = ql + (i64)(ok ? row : row0) * 128 + 16 * part;
      nq[k] = ok ? 16 : 0;
      dq[k] = r * 64 + 16 * (part ^ ((r >> 1) & 3));
      h[k] = qh + (i64)(ok ? row : row0) * 64 + 8 * part;
      nh[k] = ok ? 8 : 0;
      dh[k] = Geo6::OQH + r * 32 + 8 * (part ^ ((r >> 2) & 1));
    }
    const int row = row0 + tid;
    const bool ok = row < N;
    s = sc + (i64)(ok ? row : row0) * 16; ns = ok ? 8 : 0; ds = Geo6::OSC + tid * 8;
    const int r2 = 2 * tid, row2 = row0 + r2;
    const bool ok2 = tid < R / 2 && row2 < N;
    d = d6 + (i64)(ok2 ? row2 : row0) * 2; nd = ok2 ? 4 : 0; dd = Geo6::OD + (tid < R / 2 ? r2 : 0) * 2;
    pd = tid < R / 2;
#pragma unroll
    for (int k = 0; k < NX; ++k) {
      const int i = tid + k * NTH, tt = i >> 4, part = i & 15;
      const bool in = i < NT * 128, okx = in && tt < T;
      x[k] = xp + (i64)(okx ? tt : 0) * ldx + 8 * part;
      nx[k] = okx ? 16 : 0;
      px[k] = in;
      dx[k] = Geo6::W + 2 * ((in ? tt : 0) * XP_STRIDE + 8 * part);
    }
  }
  __device__ __forceinline__ void piece0(u32 base, i64 b, int hf) const {
    const i64 oq = b * sq + 64 * hf;
#pragma unroll
    for (int k = 0; k < 4; ++k) cpa16(base + dq[k], q[k] + oq, nq[k]);
  }
  __device__ __forceinline__ void piece1(u32 base, i64 b, int hf) const {
    const i64 oh = b * sh + 32 * hf;
#pragma unroll
    for (int k = 0; k < 4; ++k) cpa8(base + dh[k], h[k] + oh, nh[k]);
    cpa8(base + ds, s + b * ss + 8 * hf, ns);
    cpa4p(base + dd, d + b * sd, nd, pd);
  }
  __device__ __forceinline__ void piece2(u32 base, i64 b, int hf) const {
    const int ox = 256 * (int)b + 128 * hf;
#pragma unroll
    for (int k = 0; k < NX; ++k) {
      if ((k + 1) * NTH <= NT * 128) cpa16(base + dx[k], x[k] + ox, nx[k]);
      else cpa16p(base + dx[k], x[k] + ox, nx[k], px[k]);
    }
  }
};

template <int NT>
__device__ __forceinline__ void stage_compute6(const unsigned char* st, float (&acc)[2][NT][4], const Loader6<NT>& ld,
    bool has_next, u32 nb_base, i64 nb_b, int nb_hf) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int swl = (g >> 1) & 3, swh = (g >> 2) & 1;
  const half* sx = reinterpret_cast<const half*>(st + Geo6::W);
  const int shl = 2 * (c & 1);
  const half2 k1056 = u2h(0x64206420u), k1536 = u2h(0x66006600u);
  half2 d2[2][2];
  uint2 scw[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r = warp * 32 + i * 16 + g + 8 * rr;
      d2[i][rr] = __half2half2(*reinterpret_cast<const half*>(st + Geo6::OD + r * 2));
      scw[i][rr] = *reinterpret_cast<const uint2*>(st + Geo6::OSC + r * 8);
    }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint4 xb[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n)
      xb[n] = *reinterpret_cast<const uint4*>(sx + (n * 8 + g) * XP_STRIDE + 8 * (4 * q + c));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      u32 lo[2][2], hi[2][2];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 32 + i * 16 + g + 8 * rr;
        const u32 v = *reinterpret_cast<const u32*>(st + r * 64 + 16 * (q ^ swl) + 4 * c), v8 = v >> 8;
        const u32 hb = *reinterpret_cast<const u32*>(st + Geo6::OQH + r * 32 + 8 * (q ^ swh) + 4 * (c >> 1)),
                  hb8 = hb >> 8;
        half2 sl, sh;
        q6_scales5(q < 2 ? scw[i][rr].x : scw[i][rr].y, (q & 1) ? 0x7352u : 0x7150u, d2[i][rr], sl, sh);
        const u32 l0 = lop3_or(v, 0x000F000Fu, 0x64006400u) | (((hb >> shl) & 0x00030003u) << 4);
        const u32 l1 = lop3_or(v8, 0x000F000Fu, 0x64006400u) | (((hb8 >> shl) & 0x00030003u) << 4);
        const u32 h0 = lop3_or(v, 0x00F000F0u, 0x64006400u) | (((hb >> (shl + 4)) & 0x00030003u) << 8);
        const u32 h1 = lop3_or(v8, 0x00F000F0u, 0x64006400u) | (((hb8 >> (shl + 4)) & 0x00030003u) << 8);
        lo[rr][0] = h2u(__hmul2(__hsub2(u2h(l0), k1056), sl));
        lo[rr][1] = h2u(__hmul2(__hsub2(u2h(l1), k1056), sl));
        hi[rr][0] = h2u(__hmul2(__hsub2(u2h(h0), k1536), sh));
        hi[rr][1] = h2u(__hmul2(__hsub2(u2h(h1), k1536), sh));
      }
      const u32 A1[4] = {lo[0][0], lo[1][0], lo[0][1], lo[1][1]};
      const u32 A2[4] = {hi[0][0], hi[1][0], hi[0][1], hi[1][1]};
#pragma unroll
      for (int n = 0; n < NT; ++n) { const u32 B1[2] = {xb[n].x, xb[n].y}; mma_nv(acc[i][n], A1, B1); }
#pragma unroll
      for (int n = 0; n < NT; ++n) { const u32 B2[2] = {xb[n].z, xb[n].w}; mma_nv(acc[i][n], A2, B2); }
      if (has_next && q == 0) {
        if (i == 0) ld.piece0(nb_base, nb_b, nb_hf);
        else ld.piece1(nb_base, nb_b, nb_hf);
      }
      if (has_next && q == 1 && i == 0) ld.piece2(nb_base, nb_b, nb_hf);
    }
  }
}

template <int NT>
__device__ __forceinline__ void bgemm6_body(const i64* __restrict__ table, int nseg, int S, int nb,
    const half* __restrict__ xp, int T, int ldx, float* __restrict__ ws, int ws_ld) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int R = Geo6::ROWS;
  constexpr int STAGE = Geo6::W + NT * 8 * XP_STRIDE * 2;
  __shared__ i64 stab[BSEG * BSEG_FIELDS];
  for (int i = threadIdx.x; i < nseg * BSEG_FIELDS; i += blockDim.x) stab[i] = table[i];
  __syncthreads();
  const int u = blockIdx.x;
  int s = 0;
  while (s + 1 < nseg && u >= (int)stab[(s + 1) * BSEG_FIELDS + 8]) ++s;
  const i64* seg = stab + s * BSEG_FIELDS;
  const int N = (int)seg[6];
  const int ul = u - (int)seg[8], rt = ul / S, ks = ul - rt * S;
  const int row0 = rt * R;
  const int kb0 = (int)((i64)ks * nb / S), kb1 = (int)((i64)(ks + 1) * nb / S);
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
  const int steps = 2 * (kb1 - kb0);
  if (steps > 0) {
    const Loader6<NT> ld(seg, N, row0, xp, T, ldx);
    const u32 sbase = (u32)__cvta_generic_to_shared(smem);
    ld.piece0(sbase, kb0, 0);
    ld.piece1(sbase, kb0, 0);
    ld.piece2(sbase, kb0, 0);
    cp_commit();
    for (int it = 0; it < steps; ++it) {
      cp_wait0();
      __syncthreads();
      const int nx = it + 1;
      stage_compute6<NT>(smem + (it & 1) * STAGE, acc, ld, nx < steps, sbase + (nx & 1) * STAGE, kb0 + (nx >> 1),
                         nx & 1);
      cp_commit();
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const bool full = row0 + R <= N && T == NT * 8;
  if (S == 1) {
    float* out = reinterpret_cast<float*>(seg[4]);
    const i64 ldo = seg[5];
    const bool accum = seg[7] != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
          if (full || (row < N && t < T)) {
            float* o = out + (i64)t * ldo + row;
            *o = accum ? *o + acc[i][n][e] : acc[i][n][e];
          }
        }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
          if (full || (row < N && t < T)) ws[((i64)ks * 64 + t) * ws_ld + seg[9] + row] = acc[i][n][e];
        }
  }
}

#define BGEMM6_ENTRY(NT) \
extern "C" __global__ void __launch_bounds__(256) bgemm6_q14_n##NT(const i64* table, int nseg, int S, \
    int nb, const half* xp, int T, int ldx, float* ws, int ws_ld) { \
  bgemm6_body<NT>(table, nseg, S, nb, xp, T, ldx, ws, ws_ld); }
BGEMM6_ENTRY(1) BGEMM6_ENTRY(2) BGEMM6_ENTRY(3) BGEMM6_ENTRY(4) BGEMM6_ENTRY(5) BGEMM6_ENTRY(6) BGEMM6_ENTRY(7)
BGEMM6_ENTRY(8)

// ------------------------------------------------------------------ v7: stream-K over the v5 (Q4R) / v6 (Q6R) tiles
// One CTA per SM; the (tile, super-block) work of a plan is cut into equal contiguous shares, so no SM idles
// in a last partial wave.  A CTA walks its items (tile, kb0, kb1) in order with the v5/v6 pipeline; a tile it
// covers whole is written (or added) directly, a tile split between CTAs leaves one partial per part in `ws`
// and bgemm7_fixup sums the parts in order (deterministic).  Item: seg, row0, kb0, kb1, slot (-1 = whole).
template <int QT, int NT> struct Traits7;
template <int NT> struct Traits7<12, NT> {
  using L = Loader5<12, NT>;
  static constexpr int W = Geo3<12>::W;
  __device__ __forceinline__ static void compute(const unsigned char* st, float (&acc)[2][NT][4], const L& ld,
                                                 bool hn, u32 nbase, i64 b, int hf) {
    stage_compute5<12, NT>(st, acc, ld, hn, nbase, b, hf);
  }
};
template <int NT> struct Traits7<14, NT> {
  using L = Loader6<NT>;
  static constexpr int W = Geo6::W;
  __device__ __forceinline__ static void compute(const unsigned char* st, float (&acc)[2][NT][4], const L& ld,
                                                 bool hn, u32 nbase, i64 b, int hf) {
    stage_compute6<NT>(st, acc, ld, hn, nbase, b, hf);
  }
};

template <int QT, int NT>
__device__ __forceinline__ void bgemm7_body(const i64* __restrict__ table, int nseg, const int* __restrict__ items,
    const int* __restrict__ cta_begin, const half* __restrict__ xp, int T, int ldx, float* __restrict__ ws) {
  using Tr = Traits7<QT, NT>;
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int R = 256;
  constexpr int STAGE = Tr::W + NT * 8 * XP_STRIDE * 2;
  __shared__ i64 stab[BSEG * BSEG_FIELDS];
  for (int i = threadIdx.x; i < nseg * BSEG_FIELDS; i += blockDim.x) stab[i] = table[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const u32 sbase = (u32)__cvta_generic_to_shared(smem);
  const int i0 = cta_begin[blockIdx.x], i1 = cta_begin[blockIdx.x + 1];
  for (int item = i0; item < i1; ++item) {
    const int* it5 = items + 5 * item;
    const i64* seg = stab + it5[0] * BSEG_FIELDS;
    const int N = (int)seg[6], row0 = it5[1], kb0 = it5[2], kb1 = it5[3], slot = it5[4];
    float acc[2][NT][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][n][e] = 0.f;
    const int steps = 2 * (kb1 - kb0);
    {
      const typename Tr::L ld(seg, N, row0, xp, T, ldx);
      ld.piece0(sbase, kb0, 0);
      ld.piece1(sbase, kb0, 0);
      ld.piece2(sbase, kb0, 0);
      cp_commit();
      for (int it = 0; it < steps; ++it) {
        cp_wait0();
        __syncthreads();
        const int nx = it + 1;
        Tr::compute(smem + (it & 1) * STAGE, acc, ld, nx < steps, sbase + (nx & 1) * STAGE, kb0 + (nx >> 1), nx & 1);
        cp_commit();
      }
    }
    const bool full = row0 + R <= N && T == NT * 8;
    if (slot < 0) {
      float* out = reinterpret_cast<float*>(seg[4]);
      const i64 ldo = seg[5];
      const bool accum = seg[7] != 0;
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int row = row0 + warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
            if (full || (row < N && t < T)) {
              float* o = out + (i64)t * ldo + row;
              *o = accum ? *o + acc[i][n][e] : acc[i][n][e];
            }
          }
    } else {
      float* w = ws + (i64)slot * 64 * R;
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int rl = warp * 32 + i * 16 + g + (e >> 1) * 8, t = n * 8 + 2 * c + (e & 1);
            if (t < T) w[(i64)t * R + rl] = acc[i][n][e];
          }
    }
    __syncthreads();     // every warp is done with the stage buffers before the next item's first loads
  }
}

#define BGEMM7_ENTRY(QT, NT) \
extern "C" __global__ void __launch_bounds__(256) bgemm7_q##QT##_n##NT(const i64* table, int nseg, const int* items, \
    const int* cta_begin, const half* xp, int T, int ldx, float* ws) { \
  bgemm7_body<QT, NT>(table, nseg, items, cta_begin, xp, T, ldx, ws); }
#define BGEMM7_NT(QT) BGEMM7_ENTRY(QT, 1) BGEMM7_ENTRY(QT, 2) BGEMM7_ENTRY(QT, 3) BGEMM7_ENTRY(QT, 4) \
  BGEMM7_ENTRY(QT, 5) BGEMM7_ENTRY(QT, 6) BGEMM7_ENTRY(QT, 7) BGEMM7_ENTRY(QT, 8)
BGEMM7_NT(12)
BGEMM7_NT(14)

// split tiles: fix = (seg, row0, slot0, nparts) per tile; grid (nfix, T), block 256: out (+)= sum of the parts in order
extern "C" __global__ void __launch_bounds__(256) bgemm7_fixup(const i64* __restrict__ table, const int* __restrict__ fix,
    const float* __restrict__ ws, int T) {
  const int* f = fix + 4 * blockIdx.x;
  const i64* seg = table + f[0] * BSEG_FIELDS;
  const int N = (int)seg[6], row0 = f[1], slot0 = f[2], np = f[3];
  const int t = blockIdx.y, r = threadIdx.x, row = row0 + r;
  if (row >= N || t >= T) return;
  float v = ws[((i64)slot0 * 64 + t) * 256 + r];
  for (int j = 1; j < np; ++j) v += ws[((i64)(slot0 + j) * 64 + t) * 256 + r];
  float* o = reinterpret_cast<float*>(seg[4]) + (i64)t * seg[5] + row;
  *o = seg[7] ? *o + v : v;
}

// fp32 x [T][K] -> fp16 XP2 order (see above); modes as to_xp.  grid = T, block = 256
extern "C" __global__ void __launch_bounds__(256) to_xp2(const float* __restrict__ x, const float* __restrict__ x2,
    const float* __restrict__ w, float eps, int K, int mode, i64 ldx, half* __restrict__ xp, i64 ldo) {
  __shared__ float red[8];
  const int t = blockIdx.x;
  const float* xr = x + (i64)t * ldx;
  float scale = 1.f;
  if (mode == 1) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    scale = rsqrtf(tot / (float)K + eps);
  }
  half2* out = reinterpret_cast<half2*>(xp + (i64)t * ldo);
  // i = 128 b + 4 u + s2: half2 s2 of quad u = (slot 2 s2, slot 2 s2 + 1)
  for (int i = threadIdx.x; i < K / 2; i += blockDim.x) {
    const int b = i >> 7, u = (i >> 2) & 31, s2 = i & 3;
    const int kA = (s2 & 1) ? 1 : 0;                 // s2: 0 -> (lo B0, lo B2), 1 -> (lo B1, lo B3), 2 -> hi B0/B2, 3 -> hi B1/B3
    const int nibhi = s2 >> 1;
    const int p0 = 4 * u + kA, p1 = p0 + 2;            // byte indices within the super-block
    const int k0 = 256 * b + 64 * (p0 >> 5) + (p0 & 31) + 32 * nibhi;
    const int k1 = 256 * b + 64 * (p1 >> 5) + (p1 & 31) + 32 * nibhi;
    float v0 = xr[k0], v1 = xr[k1];
    if (mode == 1) { v0 = v0 * scale * w[k0]; v1 = v1 * scale * w[k1]; }
    else if (mode == 2) { const float* x2r = x2 + (i64)t * ldx; v0 = silu_f(v0) * x2r[k0]; v1 = silu_f(v1) * x2r[k1]; }
    out[i] = __floats2half2_rn(v0, v1);
  }
}

// ------------------------------------------------------------------ batched decode step: B sequences x 1 token
__device__ __forceinline__ float bwarp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float bwarp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Gated delta-net, one token per sequence: ops.py gdn_body (T = 1) with the sequence on grid.y.
// qkv [B][C], z [B][KV], braw/araw [B][NV]; S [B][NV][128][128] updated in place (a block owns one head's
// state); conv [2][B][3][C]: history read from parity ctl[0] & 1, written to the other parity (value heads
// share their key head's q/k history, so reading and writing one copy would race); out [B][KV] fp32.
extern "C" __global__ void __launch_bounds__(128) bgdn_step(const float* __restrict__ qkv, const float* __restrict__ z,
    const float* __restrict__ braw, const float* __restrict__ araw, const float* __restrict__ convw,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, const float* __restrict__ norm_w, float eps,
    float* __restrict__ S, float* __restrict__ conv, const int* __restrict__ ctl, int NK, int B,
    float* __restrict__ out) {
  const int NV = gridDim.x, C = 256 * NK + 128 * NV, KV = 128 * NV;
  const int h = blockIdx.x, sq_ = blockIdx.y, kh = h % NK, v = threadIdx.x, lane = v & 31, warp = v >> 5;
  __shared__ float sq[128], sk[128], red[8];
  const i64 HS = 128 * 128;
  float* Sp = S + ((i64)sq_ * NV + h) * HS;
  float s[128];
#pragma unroll
  for (int k = 0; k < 128; ++k) s[k] = Sp[k * 128 + v];
  const int cq = 128 * kh + v, ck = 128 * NK + 128 * kh + v, cv = 256 * NK + 128 * h + v;
  const int par = ctl[0] & 1;
  const float* cin = conv + ((i64)par * B + sq_) * 3 * C;
  float* co = conv + ((i64)(par ^ 1) * B + sq_) * 3 * C;
  float hq0 = cin[cq], hq1 = cin[C + cq], hq2 = cin[2 * C + cq];
  float hk0 = cin[ck], hk1 = cin[C + ck], hk2 = cin[2 * C + ck];
  float hv0 = cin[cv], hv1 = cin[C + cv], hv2 = cin[2 * C + cv];
  const float4 wq = reinterpret_cast<const float4*>(convw)[cq];
  const float4 wk = reinterpret_cast<const float4*>(convw)[ck];
  const float4 wv = reinterpret_cast<const float4*>(convw)[cv];
  const float A = ssm_a[h], dtb = dt_bias[h], nw = norm_w[v];
  const float qscale = rsqrtf(128.f);
  const float* row = qkv + (i64)sq_ * C;
  const float xq = row[cq], xk = row[ck], xv = row[cv];
  float yq = wq.x * hq0 + wq.y * hq1 + wq.z * hq2 + wq.w * xq;
  float yk = wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * xk;
  float yv = wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * xv;
  hq0 = hq1; hq1 = hq2; hq2 = xq;
  hk0 = hk1; hk1 = hk2; hk2 = xk;
  hv0 = hv1; hv1 = hv2; hv2 = xv;
  yq = silu_f(yq); yk = silu_f(yk); yv = silu_f(yv);
  float aq = bwarp_sum(yq * yq), ak = bwarp_sum(yk * yk);
  if (lane == 0) { red[warp] = aq; red[4 + warp] = ak; }
  __syncthreads();
  const float nq = red[0] + red[1] + red[2] + red[3];
  const float nk = red[4] + red[5] + red[6] + red[7];
  sq[v] = yq * rsqrtf(nq + 1e-6f) * qscale;
  sk[v] = yk * rsqrtf(nk + 1e-6f);
  const float sp = araw[(i64)sq_ * NV + h] + dtb;
  const float g = A * (sp > 20.f ? sp : log1pf(__expf(sp)));
  const float decay = __expf(g);
  const float beta = 1.f / (1.f + __expf(-braw[(i64)sq_ * NV + h]));
  __syncthreads();
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 128; ++k) kv += s[k] * sk[k];
  const float delta = (yv - decay * kv) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 128; ++k) { s[k] = s[k] * decay + sk[k] * delta; o += s[k] * sq[k]; }
#pragma unroll
  for (int k = 0; k < 128; ++k) Sp[k * 128 + v] = s[k];
  co[cv] = hv0; co[C + cv] = hv1; co[2 * C + cv] = hv2;
  if (h < NK) {
    co[cq] = hq0; co[C + cq] = hq1; co[2 * C + cq] = hq2;
    co[ck] = hk0; co[C + ck] = hk1; co[2 * C + ck] = hk2;
  }
  const float ao = bwarp_sum(o * o);
  __syncthreads();
  if (lane == 0) red[warp] = ao;
  __syncthreads();
  const float rms = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
  out[(i64)sq_ * KV + 128 * h + v] = o * rms * nw * silu_f(z[(i64)sq_ * KV + 128 * h + v]);
}

// bgdn_step with the same arithmetic in an order that needs fewer registers: the convolution, its history and
// the q/k norms first (nothing of them stays live but sq/sk in shared memory, v, decay and beta), then the
// state column, so 3 blocks fit an SM (bgdn_step: 255 registers + spills, 2 blocks) and more of the state
// streams at once.  Bit-identical to bgdn_step.
extern "C" __global__ void __launch_bounds__(128, 3) bgdn_step2(const float* __restrict__ qkv, const float* __restrict__ z,
    const float* __restrict__ braw, const float* __restrict__ araw, const float* __restrict__ convw,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, const float* __restrict__ norm_w, float eps,
    float* __restrict__ S, float* __restrict__ conv, const int* __restrict__ ctl, int NK, int B,
    float* __restrict__ out) {
  const int NV = gridDim.x, C = 256 * NK + 128 * NV, KV = 128 * NV;
  const int h = blockIdx.x, sq_ = blockIdx.y, kh = h % NK, v = threadIdx.x, lane = v & 31, warp = v >> 5;
  __shared__ float sq[128], sk[128], red[8];
  const int cq = 128 * kh + v, ck = 128 * NK + 128 * kh + v, cv = 256 * NK + 128 * h + v;
  const int par = ctl[0] & 1;
  const float* cin = conv + ((i64)par * B + sq_) * 3 * C;
  float* co = conv + ((i64)(par ^ 1) * B + sq_) * 3 * C;
  const float* row = qkv + (i64)sq_ * C;
  float yq, yk, yv;
  {
    const float hq0 = cin[cq], hq1 = cin[C + cq], hq2 = cin[2 * C + cq];
    const float hk0 = cin[ck], hk1 = cin[C + ck], hk2 = cin[2 * C + ck];
    const float hv0 = cin[cv], hv1 = cin[C + cv], hv2 = cin[2 * C + cv];
    const float4 wq = reinterpret_cast<const float4*>(convw)[cq];
    const float4 wk = reinterpret_cast<const float4*>(convw)[ck];
    const float4 wv = reinterpret_cast<const float4*>(convw)[cv];
    const float xq = row[cq], xk = row[ck], xv = row[cv];
    yq = wq.x * hq0 + wq.y * hq1 + wq.z * hq2 + wq.w * xq;
    yk = wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * xk;
    yv = wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * xv;
    co[cv] = hv1; co[C + cv] = hv2; co[2 * C + cv] = xv;
    if (h < NK) {
      co[cq] = hq1; co[C + cq] = hq2; co[2 * C + cq] = xq;
      co[ck] = hk1; co[C + ck] = hk2; co[2 * C + ck] = xk;
    }
  }
  yq = silu_f(yq); yk = silu_f(yk); yv = silu_f(yv);
  const float aq = bwarp_sum(yq * yq), ak = bwarp_sum(yk * yk);
  if (lane == 0) { red[warp] = aq; red[4 + warp] = ak; }
  __syncthreads();
  const float nq = red[0] + red[1] + red[2] + red[3];
  const float nk = red[4] + red[5] + red[6] + red[7];
  sq[v] = yq * rsqrtf(nq + 1e-6f) * rsqrtf(128.f);
  sk[v] = yk * rsqrtf(nk + 1e-6f);
  const float sp = araw[(i64)sq_ * NV + h] + dt_bias[h];
  const float g = ssm_a[h] * (sp > 20.f ? sp : log1pf(__expf(sp)));
  const float decay = __expf(g);
  const float beta = 1.f / (1.f + __expf(-braw[(i64)sq_ * NV + h]));
  __syncthreads();
  const i64 HS = 128 * 128;
  float* Sp = S + ((i64)sq_ * NV + h) * HS;
  float s[128];
#pragma unroll
  for (int k = 0; k < 128; ++k) s[k] = Sp[k * 128 + v];
  float kv = 0.f;
#pragma unroll
  for (int k = 0; k < 128; ++k) kv += s[k] * sk[k];
  const float delta = (yv - decay * kv) * beta;
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < 128; ++k) { s[k] = s[k] * decay + sk[k] * delta; o += s[k] * sq[k]; }
#pragma unroll
  for (int k = 0; k < 128; ++k) Sp[k * 128 + v] = s[k];
  const float ao = bwarp_sum(o * o);
  __syncthreads();
  if (lane == 0) red[warp] = ao;
  __syncthreads();
  const float rms = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
  out[(i64)sq_ * KV + 128 * h + v] = o * rms * norm_w[v] * silu_f(z[(i64)sq_ * KV + 128 * h + v]);
}

// Attention prep, one token per sequence (ops.py attn_prep): grid (NQ + NKV, B), block 256.
// qg [B][NQ*512], kr/vr [B][NKV*256]; pos[b] = position of sequence b's token; q_out [B][NQ][256];
// K/V caches fp16 [B][ctx][NKV][256].
extern "C" __global__ void __launch_bounds__(256) battn_prep(const float* __restrict__ qg, const float* __restrict__ kr,
    const float* __restrict__ vr, const float* __restrict__ qnw, const float* __restrict__ knw, float eps,
    float rope_base, int rope_dim, const int* __restrict__ pos_arr, int NQ, int ctx, float* __restrict__ q_out,
    half* __restrict__ kc, half* __restrict__ vc) {
  __shared__ float red[8], xs[256];
  const int NKV = gridDim.x - NQ;
  const int head = blockIdx.x, b = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5;
  const int pos = pos_arr[b];
  const bool isq = head < NQ;
  float x = isq ? qg[(i64)b * NQ * 512 + 512 * head + d] : kr[(i64)b * NKV * 256 + 256 * (head - NQ) + d];
  float ss = bwarp_sum(x * x);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  x = x * rsqrtf(tot / 256.f + eps) * (isq ? qnw[d] : knw[d]);
  xs[d] = x;
  __syncthreads();
  const int half_dim = rope_dim >> 1;
  if (d < rope_dim) {
    const int i = d < half_dim ? d : d - half_dim;
    const float theta = (float)pos * powf(rope_base, -2.f * (float)i / (float)rope_dim);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    x = d < half_dim ? x * cs - xs[d + half_dim] * sn : x * cs + xs[d - half_dim] * sn;
  }
  if (isq) {
    q_out[((i64)b * NQ + head) * 256 + d] = x;
  } else {
    const int kvh = head - NQ;
    const i64 off = (((i64)b * ctx + pos) * NKV + kvh) * 256 + d;
    kc[off] = __float2half_rn(x);
    vc[off] = __float2half_rn(vr[(i64)b * NKV * 256 + 256 * kvh + d]);
  }
}

// Split-K decode attention, one token per sequence, G = 4 q heads per kv head (ops.py attn_dec_body, T = 1):
// grid (NKV, nsplit, B), block 256.  Keys [0, pos[b]] of sequence b.  part_m/l [B][NKV][nsplit][4],
// part_o [B][NKV][nsplit][4][256].
extern "C" __global__ void __launch_bounds__(256) battn_decode(const float* __restrict__ q, const half* __restrict__ kc,
    const half* __restrict__ vc, const int* __restrict__ pos_arr, int ctx, int chunk, float scale,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
  constexpr int G = 4, R = 4;
  __shared__ float sq[R][256];
  __shared__ half sk[32][264];
  __shared__ half sv[32][256];
  __shared__ float sp[R][32];
  __shared__ float sm[R], sl[R], salpha[R];
  const int kvh = blockIdx.x, NKV = gridDim.x, NQ = G * NKV, split = blockIdx.y, nsplit = gridDim.y, b = blockIdx.z;
  const int tid = threadIdx.x;
  const int pos0 = pos_arr[b];
  const int nkeys = pos0 + 1;
  const int per = max(chunk, ((nkeys + nsplit - 1) / nsplit + 31) / 32 * 32);
  const int k0 = split * per;
  const int k1 = min(nkeys, k0 + per);
  const i64 pbase = ((i64)b * NKV + kvh) * nsplit + split;
  if (k0 >= nkeys) {
    if (tid < R) { part_m[pbase * R + tid] = -INFINITY; part_l[pbase * R + tid] = 0.f; }
    return;
  }
  const half* kb = kc + (i64)b * ctx * NKV * 256;
  const half* vb = vc + (i64)b * ctx * NKV * 256;
  for (int i = tid; i < R * 256; i += 256) {
    const int r = i >> 8, dd = i & 255;
    sq[r][dd] = q[((i64)b * NQ + G * kvh + r) * 256 + dd] * scale;
  }
  if (tid < R) { sm[tid] = -INFINITY; sl[tid] = 0.f; }
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  for (int kt = k0; kt < k1; kt += 32) {
    const int nk = min(32, k1 - kt);
    __syncthreads();
    for (int i = tid; i < 32 * 32; i += 256) {
      const int j = i >> 5, c = i & 31;
      uint4 kvv = make_uint4(0, 0, 0, 0), vvv = make_uint4(0, 0, 0, 0);
      if (j < nk) {
        const i64 off = ((i64)(kt + j) * NKV + kvh) * 256 + 8 * c;
        kvv = *reinterpret_cast<const uint4*>(kb + off);
        vvv = *reinterpret_cast<const uint4*>(vb + off);
      }
      *reinterpret_cast<uint4*>(&sk[j][8 * c]) = kvv;
      *reinterpret_cast<uint4*>(&sv[j][8 * c]) = vvv;
    }
    __syncthreads();
    for (int pidx = tid >> 2; pidx < R * 32; pidx += 64) {
      const int r = pidx >> 5, j = pidx & 31, part = tid & 3;
      float sacc = 0.f;
      const half2* kr2 = reinterpret_cast<const half2*>(&sk[j][0]);
      const float2* qr2 = reinterpret_cast<const float2*>(&sq[r][0]);
#pragma unroll 8
      for (int dd = 0; dd < 32; ++dd) {
        const int w = 4 * dd + part;
        const float2 kf = __half22float2(kr2[w]);
        const float2 qf = qr2[w];
        sacc += qf.x * kf.x + qf.y * kf.y;
      }
      sacc += __shfl_xor_sync(0xffffffffu, sacc, 1);
      sacc += __shfl_xor_sync(0xffffffffu, sacc, 2);
      if (part == 0) sp[r][j] = (j < nk && (kt + j) <= pos0) ? sacc : -INFINITY;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int r = warp; r < R; r += 8) {
      const float sc = sp[r][lane];
      const float mt = bwarp_max(sc);
      const float mold = sm[r];
      const float mnew = fmaxf(mold, mt);
      const float pp = mnew == -INFINITY ? 0.f : __expf(sc - mnew);
      const float ps = bwarp_sum(pp);
      sp[r][lane] = pp;
      if (lane == 0) {
        const float a = mold == -INFINITY ? 0.f : __expf(mold - mnew);
        salpha[r] = a;
        sl[r] = sl[r] * a + ps;
        sm[r] = mnew;
      }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] *= salpha[r];
    for (int j = 0; j < nk; ++j) {
      const float vv = __half2float(sv[j][tid]);
#pragma unroll
      for (int r = 0; r < R; ++r) acc[r] += sp[r][j] * vv;
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r) part_o[(pbase * R + r) * 256 + tid] = acc[r];
  if (tid < R) { part_m[pbase * R + tid] = sm[tid]; part_l[pbase * R + tid] = sl[tid]; }
}

// combine the splits, sigmoid output gate: grid (NQ, B), block 256 -> out [B][NQ*256] fp32
extern "C" __global__ void __launch_bounds__(256) battn_combine(const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ part_o, int nsplit, const float* __restrict__ qg,
    float* __restrict__ out) {
  constexpr int G = 4;
  const int NQ = gridDim.x, NKV = NQ / G;
  const int qh = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
  const int kvh = qh / G, r = qh - G * kvh;
  const i64 base = ((i64)b * NKV + kvh) * nsplit;
  float m = -INFINITY;
  for (int s = 0; s < nsplit; ++s) m = fmaxf(m, part_m[(base + s) * G + r]);
  float l = 0.f, o = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    const i64 pb = (base + s) * G + r;
    const float ms = part_m[pb];
    if (ms == -INFINITY) continue;
    const float w = __expf(ms - m);
    l += part_l[pb] * w;
    o += part_o[pb * 256 + d] * w;
  }
  o = o / l;
  const float gate = qg[(i64)b * NQ * 512 + 512 * qh + 256 + d];
  out[(i64)b * NQ * 256 + 256 * qh + d] = o / (1.f + __expf(-gate));
}

// prompt tokens through the step: the token after position pos[b] is prompt[b][pos[b] + 1] while that is
// inside the prompt (plen[b] = 0: never) - runs after the argmax, before badvance
extern "C" __global__ void bforce(long long* __restrict__ ids, const int* __restrict__ pos,
    const long long* __restrict__ prompt, const int* __restrict__ plen, int ld, int B) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B) {
    const int p = pos[b] + 1;
    if (p < plen[b]) ids[b] = prompt[(i64)b * ld + p];
  }
}

// after a step: every active sequence's position + 1, the step counter + 1 (conv parity)
extern "C" __global__ void badvance(int* __restrict__ pos_arr, int B, int* __restrict__ ctl) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < B) pos_arr[i] += 1;
  if (i == 0) ctl[0] += 1;
}

// ------------------------------------------------------------------ activations in byte-pair order
// x fp32 [T][K] (row stride ldx) -> xp fp16 [T][K] (row stride ldo):  xp[256b + 2p + h] = y[256b + 64j + 32h + e],
// p = 32j + e.  mode 0: y = x;  1: y = x * rsqrt(mean(x^2) + eps) * w  (RMSNorm);  2: y = silu(x) * x2.
// grid = T, block = 256 (a thread per super-block slice: 256 / 256 = one element pair per iteration)
extern "C" __global__ void __launch_bounds__(256) to_xp(const float* __restrict__ x, const float* __restrict__ x2,
    const float* __restrict__ w, float eps, int K, int mode, i64 ldx, half* __restrict__ xp, i64 ldo) {
  __shared__ float red[8];
  const int t = blockIdx.x;
  const float* xr = x + (i64)t * ldx;
  float scale = 1.f;
  if (mode == 1) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    scale = rsqrtf(tot / (float)K + eps);
  }
  half2* out = reinterpret_cast<half2*>(xp + (i64)t * ldo);
  for (int i = threadIdx.x; i < K / 2; i += blockDim.x) {      // i = 128 b + p
    const int b = i >> 7, p = i & 127, j = p >> 5, e = p & 31;
    const int k0 = 256 * b + 64 * j + e, k1 = k0 + 32;
    float v0 = xr[k0], v1 = xr[k1];
    if (mode == 1) { v0 = v0 * scale * w[k0]; v1 = v1 * scale * w[k1]; }
    else if (mode == 2) { const float* x2r = x2 + (i64)t * ldx; v0 = silu_f(v0) * x2r[k0]; v1 = silu_f(v1) * x2r[k1]; }
    out[i] = __floats2half2_rn(v0, v1);
  }
}

// greedy argmax per row: logits fp32 [T][V] -> ids int64 [T]; grid = T, block = 1024 (ties: lowest index)
extern "C" __global__ void __launch_bounds__(1024) argmax_rows(const float* __restrict__ logits, int V, i64 ld,
    i64* __restrict__ ids) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const float* r = logits + (i64)blockIdx.x * ld;
  float best = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float v = r[i];
    if (v > best || (v == best && i < idx)) { best = v; idx = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
    const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
  __syncthreads();
  if (threadIdx.x < 32) {
    best = bv[threadIdx.x]; idx = bi[threadIdx.x];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best, o);
      const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
      if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (threadIdx.x == 0) ids[blockIdx.x] = idx;
  }
}
"""

_MODULE = None
_FUNCS: dict[str, object] = {}
_SMEM_SET: dict[str, int] = {}


def module():
    global _MODULE
    if _MODULE is None:
        import cupy as cp

        _MODULE = cp.RawModule(code="#ifndef INFINITY\n#define INFINITY __int_as_float(0x7f800000)\n#endif\n" + SRC,
                               options=("--std=c++17",))
    return _MODULE


def launch(name: str, grid, block, args, shared_mem: int = 0) -> None:
    fn = _FUNCS.get(name)
    if fn is None:
        fn = _FUNCS[name] = module().get_function(name)
    if shared_mem and _SMEM_SET.get(name, 0) < shared_mem:
        fn.max_dynamic_shared_size_bytes = shared_mem
        _SMEM_SET[name] = shared_mem
    with K._stream():
        fn(grid if isinstance(grid, tuple) else (grid,), block if isinstance(block, tuple) else (block,),
           args, shared_mem=shared_mem)


CTA_ROWS = 128
QS_STRIDE = 80
XP_STRIDE = 160


def gemm_smem(qtype: int, n_tiles: int) -> int:
    x = n_tiles * 8 * XP_STRIDE * 2
    if qtype == K.GGML_Q4_K:
        return CTA_ROWS * QS_STRIDE + CTA_ROWS * 2 * 4 * 2 + x
    return CTA_ROWS * QS_STRIDE + CTA_ROWS * 48 + CTA_ROWS * 4 * 4 + x


def gemm(qt: K.QTensor, xp: torch.Tensor, out: torch.Tensor, n_tokens: int, *, accumulate: bool = False) -> None:
    """``out[t, :rows] (+)= W @ x[t]`` for ``t < n_tokens`` (<= 64); ``xp`` fp16 XP-order ``[>=T, cols]``."""

    T = int(n_tokens)
    if not 0 < T <= 64:
        raise ValueError("bgemm takes 1..64 tokens")
    nt = (T + 7) // 8
    nb = qt.cols // 256
    grid = ((qt.rows + CTA_ROWS - 1) // CTA_ROWS,)
    p = qt.parts
    dims = (np.int32(qt.rows), np.int32(nb), np.int32(T), np.int32(xp.stride(0)), np.int32(out.stride(0)),
            np.int32(1 if accumulate else 0))
    smem = gemm_smem(qt.qtype, nt)
    if qt.qtype == K.GGML_Q4_K:
        launch(f"bgemm_q4r_n{nt}", grid, 128,
               (K.ptr(p["qs"]), K.ptr(p["sm"]), K.ptr(p["dm"]), K.ptr(xp), K.ptr(out)) + dims, smem)
    elif qt.qtype == K.GGML_Q6_K:
        launch(f"bgemm_q6r_n{nt}", grid, 128,
               (K.ptr(p["ql"]), K.ptr(p["qh"]), K.ptr(p["sc"]), K.ptr(p["d"]), K.ptr(xp), K.ptr(out)) + dims, smem)
    else:
        raise NotImplementedError(f"bgemm for GGML type {qt.qtype}")


def to_xp(x: torch.Tensor, xp: torch.Tensor, n_tokens: int, *, norm_w: torch.Tensor | None = None,
          eps: float = 1e-6, x2: torch.Tensor | None = None) -> None:
    """fp32 ``x[:T]`` -> fp16 XP-order activations (RMSNorm with ``norm_w``, or silu(x) * x2)."""

    T, K_ = int(n_tokens), x.shape[1]
    mode = 1 if norm_w is not None else (2 if x2 is not None else 0)
    launch("to_xp", T, 256, (K.ptr(x), K.ptr(x2), K.ptr(norm_w), np.float32(eps), np.int32(K_), np.int32(mode),
                             np.int64(x.stride(0)), K.ptr(xp), np.int64(xp.stride(0))))


def argmax_rows(logits: torch.Tensor, n_rows: int, ids: torch.Tensor) -> None:
    launch("argmax_rows", int(n_rows), 1024, (K.ptr(logits), np.int32(logits.shape[1]),
                                               np.int64(logits.stride(0)), K.ptr(ids)))


def xp_order(K_: int, device) -> torch.Tensor:
    """Index map: XP position -> original activation index (for references and tests)."""
    i = torch.arange(K_ // 2, device=device)
    b, p = i // 128, i % 128
    j, e = p // 32, p % 32
    k0 = 256 * b + 64 * j + e
    return torch.stack([k0, k0 + 32], dim=1).reshape(-1)


class GemmPlan:
    """Matrices of one quant type that read the same XP activations, multiplied by ``bgemm2`` in one launch.

    ``items``: ``(QTensor, out fp32 [>=T, >=rows], accumulate)``.  ``splits``: K-splits per 128-row tile
    (1 = write the output directly; more = partials in ``ws`` + an ordered reduction).  Chosen per call by
    :meth:`pick_splits` unless given: enough units to fill every SM several times over.
    """

    MAX_SEG = 4

    def __init__(self, items, device, *, splits: int | None = None, sms: int | None = None,
                 workspace: "Workspace | None" = None) -> None:
        if not items or len(items) > self.MAX_SEG:
            raise ValueError("a GemmPlan takes 1..4 matrices")
        q0 = items[0][0]
        if any(qt.qtype != q0.qtype or qt.cols != q0.cols for qt, _, _ in items):
            raise ValueError("matrices of one plan must share quant type and input width")
        self.qtype, self.cols, self.items = q0.qtype, q0.cols, items
        self.nb = q0.cols // 256
        rpt = getattr(self, "rows_per_tile", 128)
        self.tiles = [(qt.rows + rpt - 1) // rpt for qt, _, _ in items]
        self.total_rows = sum(qt.rows for qt, _, _ in items)
        self.sms = sms or torch.cuda.get_device_properties(device).multi_processor_count
        self.splits = splits or self.pick_splits(sum(self.tiles), self.nb, self.sms)
        fields = []
        unit = 0
        ws_row = 0
        for (qt, out, acc), tiles in zip(items, self.tiles):
            p = qt.parts
            if qt.qtype == K.GGML_Q4_K:
                ptrs = [p["qs"].data_ptr(), p["sm"].data_ptr(), p["dm"].data_ptr(), 0]
            else:
                ptrs = [p["ql"].data_ptr(), p["qh"].data_ptr(), p["sc"].data_ptr(), p["d"].data_ptr()]
            fields += ptrs + [out.data_ptr(), out.stride(0), qt.rows, int(acc), unit, ws_row]
            unit += tiles * self.splits
            ws_row += qt.rows
        self.units = unit
        self.table = torch.tensor(fields, dtype=torch.int64, device=device)
        self.nseg = len(items)
        need = self.splits * 64 * self.total_rows if self.splits > 1 else 0
        if workspace is not None:
            self.ws = workspace.reserve(need) if need else None
        else:
            self.ws = torch.empty(need, dtype=torch.float32, device=device) if need else None

    @staticmethod
    def pick_splits(tiles: int, nb: int, sms: int) -> int:
        """Smallest split (dividing nb) giving >= 4 units per SM, at most nb / 4 super-blocks short."""
        for s in (1, 2, 3, 4, 6, 8, 12, 16):
            if nb % s == 0 and nb // s >= 2 and tiles * s >= 4 * sms:
                return s
        return 1 if nb < 4 else max(s for s in (1, 2, 4) if nb % s == 0)

    def __call__(self, xp: torch.Tensor, n_tokens: int) -> None:
        T = int(n_tokens)
        if not 0 < T <= 64:
            raise ValueError("bgemm2 takes 1..64 tokens")
        nt = (T + 7) // 8
        stage = (128 * 80 + 128 * 8 + 128 * 4 if self.qtype == K.GGML_Q4_K else 128 * 80 + 128 * 48 + 128 * 8 + 128 * 2)
        smem = 2 * (stage + nt * 8 * XP_STRIDE * 2)
        ws = self.ws
        launch(f"bgemm2_q{self.qtype}_n{nt}", (self.units,), 128,
               (K.ptr(self.table), np.int32(self.nseg), np.int32(self.splits), np.int32(self.nb), K.ptr(xp),
                np.int32(T), np.int32(xp.stride(0)), K.ptr(ws), np.int32(self.total_rows)), smem)
        if self.splits > 1:
            launch("bgemm_reduce", ((self.total_rows + 255) // 256, T), 256,
                   (K.ptr(self.table), np.int32(self.nseg), np.int32(self.splits), K.ptr(ws),
                    np.int32(self.total_rows), np.int32(self.total_rows)))


class Workspace:
    """One split-K partial buffer shared by plans that run one after another (sized by the largest)."""

    def __init__(self, device) -> None:
        self.device = device
        self.buf = torch.empty(0, dtype=torch.float32, device=device)
        self._views: list = []

    def reserve(self, n: int) -> "WorkspaceView":
        if n > self.buf.numel():
            self.buf = torch.empty(n, dtype=torch.float32, device=self.device)
            for view in self._views:
                view.buf = self.buf
        view = WorkspaceView(self.buf)
        self._views.append(view)
        return view


class WorkspaceView:
    def __init__(self, buf: torch.Tensor) -> None:
        self.buf = buf

    def data_ptr(self) -> int:
        return self.buf.data_ptr()


class GemmPlan3(GemmPlan):
    """``GemmPlan`` on the v3 kernels (lop3 dequant; Q4R tiles of 256 rows / 8 warps, Q6R 192 / 6).  XP2 input."""

    KERNEL = "bgemm3"

    def __init__(self, items, device, *, splits: int | None = None, sms: int | None = None,
                 workspace: Workspace | None = None) -> None:
        self.rows_per_tile = 256 if items[0][0].qtype == K.GGML_Q4_K else 192
        super().__init__(items, device, splits=splits, sms=sms, workspace=workspace)

    def __call__(self, xp: torch.Tensor, n_tokens: int) -> None:
        T = int(n_tokens)
        if not 0 < T <= 64:
            raise ValueError("bgemm3 takes 1..64 tokens")
        nt = (T + 7) // 8
        R = self.rows_per_tile
        stage = R * 80 + R * 8 + R * 4 if self.qtype == K.GGML_Q4_K else R * 80 + R * 40 + R * 8 + R * 2
        smem = 2 * (stage + nt * 8 * XP_STRIDE * 2)
        launch(f"{self.KERNEL}_q{self.qtype}_n{nt}", (self.units,), R,
               (K.ptr(self.table), np.int32(self.nseg), np.int32(self.splits), np.int32(self.nb), K.ptr(xp),
                np.int32(T), np.int32(xp.stride(0)), K.ptr(self.ws), np.int32(self.total_rows)), smem)
        if self.splits > 1:
            launch("bgemm_reduce", ((self.total_rows + 255) // 256, T), 256,
                   (K.ptr(self.table), np.int32(self.nseg), np.int32(self.splits), K.ptr(self.ws),
                    np.int32(self.total_rows), np.int32(self.total_rows)))


class GemmPlan4(GemmPlan3):
    """``GemmPlan3`` on the v4 kernels: same tiles and arithmetic, one barrier per step, precomputed loads."""

    KERNEL = "bgemm4"


class GemmPlan5(GemmPlan3):
    """``GemmPlan3`` on the v5 kernels: same tiles and bits, scheduled for the tensor pipe (half2 scales,
    loads interleaved with the MMAs, unchecked stores of full tiles)."""

    KERNEL = "bgemm5"


class GemmPlan7:
    """Stream-K plan on the v5 (Q4R) / v6 (Q6R) tiles: one CTA per SM, equal contiguous shares of the plan's
    (256-row tile, super-block) work; tiles split between CTAs are summed in order by ``bgemm7_fixup``.
    ``items``: ``(QTensor, out fp32 [>=T, >=rows], accumulate)``, 1..4 matrices of one quant type and width."""

    MAX_SEG = 4

    def __init__(self, items, device, *, ctas: int | None = None, workspace: Workspace | None = None) -> None:
        if not items or len(items) > self.MAX_SEG:
            raise ValueError("a GemmPlan7 takes 1..4 matrices")
        q0 = items[0][0]
        if any(qt.qtype != q0.qtype or qt.cols != q0.cols for qt, _, _ in items):
            raise ValueError("matrices of one plan must share quant type and input width")
        if q0.qtype not in (K.GGML_Q4_K, K.GGML_Q6_K):
            raise NotImplementedError("bgemm7 covers Q4_K and Q6_K")
        self.qtype, self.cols, self.items = q0.qtype, q0.cols, items
        nb = self.nb = q0.cols // 256
        self.ctas = ctas or torch.cuda.get_device_properties(device).multi_processor_count
        fields = []
        tiles = []
        for s, (qt, out, acc) in enumerate(items):
            p = qt.parts
            if qt.qtype == K.GGML_Q4_K:
                ptrs = [p["qs"].data_ptr(), p["sm"].data_ptr(), p["dm"].data_ptr(), 0]
            else:
                ptrs = [p["ql"].data_ptr(), p["qh"].data_ptr(), p["sc"].data_ptr(), p["d"].data_ptr()]
            fields += ptrs + [out.data_ptr(), out.stride(0), qt.rows, int(acc), 0, 0]
            tiles += [(s, 256 * t) for t in range((qt.rows + 255) // 256)]
        self.table = torch.tensor(fields, dtype=torch.int64, device=device)
        self.nseg = len(items)
        work = len(tiles) * nb
        P = self.ctas = min(self.ctas, work)
        pieces = []                                    # (cta, tile index, kb0, kb1)
        for c in range(P):
            w, w1 = c * work // P, (c + 1) * work // P
            while w < w1:
                ti, b0 = divmod(w, nb)
                b1 = min(nb, b0 + (w1 - w))
                pieces.append((c, ti, b0, b1))
                w += b1 - b0
        parts: dict[int, list[int]] = {}
        for k, (_, ti, _, _) in enumerate(pieces):
            parts.setdefault(ti, []).append(k)
        slot_of = {}
        fix = []
        nslots = 0
        for ti, ks in parts.items():
            if len(ks) == 1:
                slot_of[ks[0]] = -1
                continue
            s, row0 = tiles[ti]
            fix += [s, row0, nslots, len(ks)]
            for k in ks:                              # pieces of one tile come in kb order
                slot_of[k] = nslots
                nslots += 1
        rows = []
        begin = [0] * (P + 1)
        for k, (c, ti, b0, b1) in enumerate(pieces):
            s, row0 = tiles[ti]
            rows += [s, row0, b0, b1, slot_of[k]]
            begin[c + 1] += 1
        for c in range(P):
            begin[c + 1] += begin[c]
        self.items_t = torch.tensor(rows, dtype=torch.int32, device=device)
        self.begin_t = torch.tensor(begin, dtype=torch.int32, device=device)
        self.nfix = len(fix) // 4
        self.fix_t = torch.tensor(fix or [0], dtype=torch.int32, device=device)
        need = nslots * 64 * 256
        if workspace is not None:
            self.ws = workspace.reserve(need) if need else None
        else:
            self.ws = torch.empty(need, dtype=torch.float32, device=device) if need else None
        self.pieces = len(pieces)

    def __call__(self, xp: torch.Tensor, n_tokens: int) -> None:
        T = int(n_tokens)
        if not 0 < T <= 64:
            raise ValueError("bgemm7 takes 1..64 tokens")
        nt = (T + 7) // 8
        stage = 256 * 92 if self.qtype == K.GGML_Q4_K else 256 * (64 + 32 + 8 + 2)
        smem = 2 * (stage + nt * 8 * XP_STRIDE * 2)
        launch(f"bgemm7_q{self.qtype}_n{nt}", (self.ctas,), 256,
               (K.ptr(self.table), np.int32(self.nseg), K.ptr(self.items_t), K.ptr(self.begin_t), K.ptr(xp),
                np.int32(T), np.int32(xp.stride(0)), K.ptr(self.ws)), smem)
        if self.nfix:
            launch("bgemm7_fixup", (self.nfix, T), 256, (K.ptr(self.table), K.ptr(self.fix_t), K.ptr(self.ws), np.int32(T)))


class GemmPlan6(GemmPlan3):
    """v5 kernels for Q4R and the 256-row (8-warp, swizzled) v6 kernel for Q6R.  Same bits as v3."""

    def __init__(self, items, device, *, splits: int | None = None, sms: int | None = None,
                 workspace: Workspace | None = None) -> None:
        self.rows_per_tile = 256
        GemmPlan.__init__(self, items, device, splits=splits, sms=sms, workspace=workspace)

    def __call__(self, xp: torch.Tensor, n_tokens: int) -> None:
        T = int(n_tokens)
        if not 0 < T <= 64:
            raise ValueError("bgemm takes 1..64 tokens")
        nt = (T + 7) // 8
        if self.qtype == K.GGML_Q4_K:
            name, stage = f"bgemm5_q12_n{nt}", 256 * 92
        else:
            name, stage = f"bgemm6_q14_n{nt}", 256 * (64 + 32 + 8 + 2)
        smem = 2 * (stage + nt * 8 * XP_STRIDE * 2)
        launch(name, (self.units,), 256,
               (K.ptr(self.table), np.int32(self.nseg), np.int32(self.splits), np.int32(self.nb), K.ptr(xp),
                np.int32(T), np.int32(xp.stride(0)), K.ptr(self.ws), np.int32(self.total_rows)), smem)
        if self.splits > 1:
            launch("bgemm_reduce", ((self.total_rows + 255) // 256, T), 256,
                   (K.ptr(self.table), np.int32(self.nseg), np.int32(self.splits), K.ptr(self.ws),
                    np.int32(self.total_rows), np.int32(self.total_rows)))


def to_xp2(x: torch.Tensor, xp: torch.Tensor, n_tokens: int, *, norm_w: torch.Tensor | None = None,
           eps: float = 1e-6, x2: torch.Tensor | None = None) -> None:
    """fp32 ``x[:T]`` -> fp16 XP2-order activations (for ``GemmPlan3``)."""

    T, K_ = int(n_tokens), x.shape[1]
    mode = 1 if norm_w is not None else (2 if x2 is not None else 0)
    launch("to_xp2", T, 256, (K.ptr(x), K.ptr(x2), K.ptr(norm_w), np.float32(eps), np.int32(K_), np.int32(mode),
                              np.int64(x.stride(0)), K.ptr(xp), np.int64(xp.stride(0))))


def xp2_order(K_: int, device) -> torch.Tensor:
    """XP2 position -> original activation index."""
    out = []
    for i in range(K_ // 2):
        b, u, s2 = i >> 7, (i >> 2) & 31, i & 3
        kA, nibhi = s2 & 1, s2 >> 1
        p0, p1 = 4 * u + kA, 4 * u + kA + 2
        out += [256 * b + 64 * (p0 >> 5) + (p0 & 31) + 32 * nibhi, 256 * b + 64 * (p1 >> 5) + (p1 & 31) + 32 * nibhi]
    return torch.tensor(out, device=device)
