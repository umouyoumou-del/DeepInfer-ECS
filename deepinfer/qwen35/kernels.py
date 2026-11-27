"""Quantized GEMV / dequant kernels for the fast Qwen3.5 path (SM86, NVRTC via CuPy).

Weights keep their GGUF values (Q4_K / Q6_K / IQ4_XS / Q8_0), so the numbers
match llama.cpp's CUDA backend: activations are quantized to int8 per 32 values
(llama.cpp's q8_1) and the dot products run on ``dp4a``.  At load time each
tensor is re-laid-out losslessly for the GEMV:

* everything is super-block-major (``[K/256][rows][...]``), so the 4 rows a
  warp reads at one super-block sit next to each other in memory;
* Q4_K ("Q4R"): ``qs`` 128 B per super-block (unchanged), the 6-bit
  scales/mins decoded to bytes (16 B), ``d``/``dmin`` as half2;
* Q6_K ("Q6R"): weights permuted so a lane's 32 weights use the same
  activation bytes as in Q4_K: ``ql`` 128 B (nibble pairs), ``qh`` 64 B (2-bit
  fields), 16 int8 scales in lane order, ``d``.  Same 210 bytes per block.
* IQ4_XS ("I4R"): the 4-bit indices in lane order, one 32-bit word per 4 weight
  pairs (nibbles 0..3 = the lane's low weights, 4..7 = its high weights), so a
  half-word is a byte-permute selector for the non-linear value table; ``d``
  and the eight 6-bit block scales in one 8-byte record (lane pair j's two
  scales as a 12-bit field at bit 16 + 12 j).  136 bytes per block, as in GGUF.
* Q8_0 ("Q8R"): the int8 weights in lane order (32 B per lane), the eight
  block scales of a super-block as halves.  272 bytes per block, as in GGUF.

Activation format "A8" (``T`` tokens, ``K`` inputs, K % 256 == 0):

* ``q``  int8  ``[T, K + K/4]``  element k at ``k + 32 * (k >> 7)`` (padding
  keeps the shared-memory loads free of bank conflicts);
* ``r``  fp32  ``[T, K/256, 8, 4]``  per (super-block, lane): scale of the
  lane's two 32-blocks and ``scale * sum(q)`` of its two 16-halves.

Every launch runs on torch's current stream, so a whole decode step can be
captured in one CUDA graph.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

_SRC = r"""
#include <cuda_fp16.h>
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned int u32;
typedef unsigned short u16;
typedef long long i64;

#define SEG_FIELDS 10
#define MAX_SEG 4

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float r = lane < nw ? red[lane] : 0.f;
  return warp_sum(r);
}
__device__ __forceinline__ float silu(float a) { return a / (1.f + __expf(-a)); }
// inline PTX: NVRTC 12.x leaves __dp4a unresolved inside templates
__device__ __forceinline__ int dp4a(int a, int b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ int dp4a_us(int a, int b, int c) {  // unsigned bytes of a x signed bytes of b
  int d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ float i2f(int x) {   // exact for |x| < 2^22, avoids the quarter-rate I2F
  return __int_as_float(0x4B400000 + x) - 12582912.f;
}
__device__ __forceinline__ float ubyte_f(u32 w, u32 sel) {   // unsigned byte `sel` of w -> float
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | sel)) - 8388608.f;
}
__device__ __forceinline__ float sbyte_f(u32 w, u32 sel) {   // signed byte `sel` of w -> float
  return i2f((int)(i8)((w >> (8 * sel)) & 0xffu));         // (__byte_perm ignores sign-replicate bits)
}
__device__ __forceinline__ int a8_pos(int k) { return k + ((k >> 7) << 5); }
// PTX prmt: unlike __byte_perm (which the compiler masks to 3-bit selectors), a selector nibble with its
// msb set replicates the sign of the selected byte.  IQ4_NL lookup of the 4 indices in the low 16 bits
// of a word as two int8x4 terms whose sum is the table value: indices < 8 hit kvalues[0..7] in the
// first term (indices >= 8 get the replicated sign there: -1, those entries are all negative) and
// indices >= 8 hit kvalues[8..15] + 1 in the second through the flipped selector (indices < 8 get the
// sign of a positive entry: 0).  4 permutes + 1 xor + 2 shifts per 8 weights, then two dp4a per 4.
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 c) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
#define IQ4_T0 0xBFAD9881u     // kvalues_iq4nl[0..3] = -127 -104 -83 -65
#define IQ4_T1 0xF6EADDCFu     //              [4..7] =  -49  -35 -22 -10
#define IQ4_U0 0x271A0E02u     // kvalues_iq4nl[8..11] + 1  =  2 14 26 39
#define IQ4_U1 0x725A4636u     //              [12..15] + 1 = 54 70 90 114

// ------------------------------------------------------------------ A8 quant
// mode 0: v = x;  mode 1: v = rmsnorm(x) * w;  mode 2: v = silu(x) * x2
// grid = (K / 1024, n tokens), block = 256: a block quantizes 1024 values (4 super-blocks);
// for mode 1 every block recomputes the sum of squares of the whole row (L2-resident).
extern "C" __global__ void __launch_bounds__(256) quant_a8(
    const float* __restrict__ x, const float* __restrict__ x2, const float* __restrict__ w,
    float eps, int K, int mode, i64 ldx, i8* __restrict__ xq, float4* __restrict__ xr) {
  __shared__ float red[8];
  __shared__ float sd[32];
  __shared__ float shs[64];
  const int t = blockIdx.y, c = blockIdx.x;
  const float* xrow = x + (i64)t * ldx;
  const float* xrow2 = x2 ? x2 + (i64)t * ldx : nullptr;
  const int KP = K + (K >> 2), nb = K >> 8;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float scale = 1.f;
  if (mode == 1) {
    float ss = 0.f;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
      const float4 v = x4[i];
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum(ss, red);
    scale = rsqrtf(ss / (float)K + eps);
  }
#pragma unroll
  for (int gi = 0; gi < 4; ++gi) {
    const int gl = warp * 4 + gi;              // 32-block within this block's 1024 values
    const int i = c * 1024 + gl * 32 + lane;
    float v = xrow[i];
    if (mode == 1) v = v * scale * w[i];
    else if (mode == 2) v = silu(v) * xrow2[i];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax > 0.f ? (int)roundf(v / d) : 0;
    xq[(i64)t * KP + a8_pos(i)] = (i8)q;
    int s = q;
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    if (lane == 0) sd[gl] = d;
    if ((lane & 15) == 0) shs[gl * 2 + (lane >> 4)] = d * (float)s;
  }
  __syncthreads();
  if (threadIdx.x < 32) {                       // 4 super-blocks x 8 lanes
    const int bl = threadIdx.x >> 3, l = threadIdx.x & 7, j = l >> 1, h = l & 1;
    const int b = c * 4 + bl;
    xr[(i64)t * nb * 8 + b * 8 + l] = make_float4(sd[8 * bl + 2 * j], sd[8 * bl + 2 * j + 1],
                                                  shs[16 * bl + 4 * j + h], shs[16 * bl + 4 * j + 2 + h]);
  }
}

// ------------------------------------------------------------------ repack (load time)
// Each repack kernel converts the raw GGUF rows [row0, row0 + nrows) (``raw`` points at row0) of an
// [N][nb]-super-block matrix into the GEMV layout of the whole matrix, so big tensors can be loaded
// through a small staging buffer.
// raw Q4_K [N][nb] x 144 B -> qs [nb][N][128], sm [nb][N][4 x u32], dm [nb][N] half2
__device__ __forceinline__ void q4k_scale_min(const u8* s, int is, int& sc, int& m) {
  if (is < 4) { sc = s[is] & 63; m = s[is + 4] & 63; }
  else { sc = (s[is + 4] & 0xF) | ((s[is - 4] >> 6) << 4); m = (s[is + 4] >> 4) | ((s[is] >> 6) << 4); }
}
extern "C" __global__ void repack_q4r(const u8* __restrict__ raw, int N, int nb, int row0, int nrows,
    u8* __restrict__ qs, u32* __restrict__ sm, u32* __restrict__ dm) {
  const i64 total = (i64)nrows * nb;
  for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
    const int lr = (int)(i / nb), b = (int)(i - (i64)lr * nb), row = row0 + lr;
    const u8* src = raw + i * 144;
    const i64 dst = (i64)b * N + row;
    const uint4* q = reinterpret_cast<const uint4*>(src + 16);
    uint4* o = reinterpret_cast<uint4*>(qs + dst * 128);
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = q[k];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int s0, m0, s1, m1;
      q4k_scale_min(src + 4, 2 * j, s0, m0);
      q4k_scale_min(src + 4, 2 * j + 1, s1, m1);
      sm[dst * 4 + j] = (u32)s0 | ((u32)s1 << 8) | ((u32)m0 << 16) | ((u32)m1 << 24);
    }
    dm[dst] = *reinterpret_cast<const u32*>(src);
  }
}

// raw Q6_K [N][nb] x 210 B -> ql [nb][N][128], qh [nb][N][64], sc [nb][N][16], d [nb][N]
// lane L = 2j+h owns weights lo(k) = 64j+16h+k and hi(k) = 64j+32+16h+k, k < 16
extern "C" __global__ void repack_q6r(const u8* __restrict__ raw, int N, int nb, int row0, int nrows,
    u8* __restrict__ ql, u8* __restrict__ qh, i8* __restrict__ sc, u16* __restrict__ d) {
  const i64 total = (i64)nrows * nb;
  for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
    const int lr = (int)(i / nb), b = (int)(i - (i64)lr * nb), row = row0 + lr;
    const u8* src = raw + i * 210;
    const i64 dst = (i64)b * N + row;
    u8 lo4[256], hi2[256];
    for (int n = 0; n < 2; ++n)
      for (int l = 0; l < 32; ++l) {
        const u8 a = src[64 * n + l], c = src[64 * n + l + 32], hb = src[128 + 32 * n + l];
        lo4[128 * n + l] = a & 15;        hi2[128 * n + l] = hb & 3;
        lo4[128 * n + l + 32] = c & 15;   hi2[128 * n + l + 32] = (hb >> 2) & 3;
        lo4[128 * n + l + 64] = a >> 4;   hi2[128 * n + l + 64] = (hb >> 4) & 3;
        lo4[128 * n + l + 96] = c >> 4;   hi2[128 * n + l + 96] = (hb >> 6) & 3;
      }
    for (int L = 0; L < 8; ++L) {
      const int j = L >> 1, h = L & 1, lo = 64 * j + 16 * h, hi = lo + 32;
      for (int k = 0; k < 16; ++k) ql[dst * 128 + 16 * L + k] = lo4[lo + k] | (lo4[hi + k] << 4);
      for (int u = 0; u < 2; ++u)
        for (int bb = 0; bb < 4; ++bb) {
          const int k0 = 4 * (2 * u) + bb, k1 = 4 * (2 * u + 1) + bb;
          qh[dst * 64 + 8 * L + 4 * u + bb] =
              hi2[lo + k0] | (hi2[lo + k1] << 2) | (hi2[hi + k0] << 4) | (hi2[hi + k1] << 6);
        }
      sc[dst * 16 + 2 * L] = (i8)src[192 + 4 * j + h];
      sc[dst * 16 + 2 * L + 1] = (i8)src[192 + 4 * j + 2 + h];
    }
    d[dst] = (u16)src[208] | ((u16)src[209] << 8);
  }
}

// raw IQ4_XS [N][nb] x 136 B (d, scales_h, scales_l[4], qs[128]) -> qs [nb][N][32 words], hs [nb][N] (8 bytes:
// d in bits 0..15, then for j = 0..3 the 6-bit block scales ls[2j] | ls[2j+1] << 6 at bit 16 + 12 j;
// weight = d * (ls - 32) * kvalues[n]).
// In the raw block, 32-block ib keeps weight 32ib+k in the low nibble of qs[16ib+k] and 32ib+16+k in its high
// nibble.  I4R word 4L+m of lane L = 2j+h: nibble i = index of lo(4m+i) = 64j+16h+4m+i, nibble 4+i = hi(4m+i).
extern "C" __global__ void repack_i4r(const u8* __restrict__ raw, int N, int nb, int row0, int nrows,
    u32* __restrict__ qs, unsigned long long* __restrict__ hs) {
  const i64 total = (i64)nrows * nb;
  for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
    const int lr = (int)(i / nb), b = (int)(i - (i64)lr * nb), row = row0 + lr;
    const u8* src = raw + i * 136;
    const u8* q = src + 8;
    const i64 dst = (i64)b * N + row;
    for (int L = 0; L < 8; ++L) {
      const int j = L >> 1, h = L & 1;
      for (int m = 0; m < 4; ++m) {
        u32 w = 0;
        for (int e = 0; e < 4; ++e) {
          const int k = 4 * m + e;
          w |= (u32)((q[32 * j + k] >> (4 * h)) & 15) << (4 * e);
          w |= (u32)((q[32 * j + 16 + k] >> (4 * h)) & 15) << (16 + 4 * e);
        }
        qs[dst * 32 + 4 * L + m] = w;
      }
    }
    const u32 sh = (u32)src[2] | ((u32)src[3] << 8);
    unsigned long long rec = (unsigned long long)src[0] | ((unsigned long long)src[1] << 8);
    for (int ib = 0; ib < 8; ++ib) {
      const u32 ls = ((src[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
      rec |= (unsigned long long)ls << (16 + 6 * ib);
    }
    hs[dst] = rec;
  }
}

// raw Q8_0 [N][8 nb] x 34 B (d, 32 x int8) -> qs [nb][N][256] (lane L = 2j+h: lo(0..15) then hi(0..15)),
// d [nb][N][8] (the super-block's eight block scales)
extern "C" __global__ void repack_q8r(const u8* __restrict__ raw, int N, int nb, int row0, int nrows,
    u8* __restrict__ qs, u16* __restrict__ d) {
  const i64 total = (i64)nrows * nb;
  for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
    const int lr = (int)(i / nb), b = (int)(i - (i64)lr * nb), row = row0 + lr;
    const u8* src = raw + i * 272;
    const i64 dst = (i64)b * N + row;
    for (int L = 0; L < 8; ++L) {
      const int j = L >> 1, h = L & 1;
      for (int k = 0; k < 16; ++k) {
        qs[dst * 256 + 32 * L + k] = src[(2 * j) * 34 + 2 + 16 * h + k];
        qs[dst * 256 + 32 * L + 16 + k] = src[(2 * j + 1) * 34 + 2 + 16 * h + k];
      }
    }
    for (int ib = 0; ib < 8; ++ib) d[dst * 8 + ib] = (u16)src[34 * ib] | ((u16)src[34 * ib + 1] << 8);
  }
}

// ------------------------------------------------------------------ GEMV
// Warp = 4 slots x 8 lanes.  Slot s handles rows r0+s, r0+s+4, ... (RPL rows per
// lane); lane L = 2j+h handles 32 weights of every super-block of its rows.
// table (int64 x SEG_FIELDS per segment; rows, row0 multiples of 4*RPL):
//   0 qs|ql  1 sm|qh  2 dm|sc  3 -|d  4 out  5 ld_out  6 rows  7 row0  8 ggml type  9 accumulate
template <int T, int RPL>
__device__ __forceinline__ void gemv_body(const i64* __restrict__ table, int nseg, int total_rows, int K,
    const i8* __restrict__ xq, const float4* __restrict__ xr) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ i64 stab[MAX_SEG * SEG_FIELDS];
  const int KP = K + (K >> 2), nb = K >> 8;
  i8* sxq = reinterpret_cast<i8*>(smem);
  float4* sxr = reinterpret_cast<float4*>(smem + T * KP);
  for (int i = threadIdx.x; i < nseg * SEG_FIELDS; i += blockDim.x) stab[i] = table[i];
  for (int i = threadIdx.x; i < T * KP / 16; i += blockDim.x)
    reinterpret_cast<uint4*>(sxq)[i] = reinterpret_cast<const uint4*>(xq)[i];
  for (int i = threadIdx.x; i < T * nb * 8; i += blockDim.x) sxr[i] = xr[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, slot = lane >> 3, L = lane & 7, j = L >> 1, h = L & 1;
  const int xlo = 64 * j + 16 * h, xhi = xlo + 32;
  const int plo = xlo + ((xlo >> 7) << 5), phi = xhi + ((xhi >> 7) << 5);
  const u32 M = 0x0F0F0F0Fu, MH = 0xF0F0F0F0u, H = 0x30303030u;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  constexpr int GR = 4 * RPL;
  const int ngroups = total_rows / GR;
  // static round-robin over row groups (an atomic work queue measured ~3% slower)
  for (int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; g < ngroups; g += nwarps) {
    const int base = g * GR;
    int s = 0;
    while (s + 1 < nseg && base >= (int)stab[(s + 1) * SEG_FIELDS + 7]) ++s;
    const i64* seg = stab + s * SEG_FIELDS;
    const int N = (int)seg[6];
    const int r0 = base - (int)seg[7] + slot;
    float acc[RPL][T];
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.f;
    const int qt = (int)seg[8];
    if (qt == 12) {
      const u8* pq = reinterpret_cast<const u8*>(seg[0]) + (i64)r0 * 128 + 16 * L;
      const u8* ps = reinterpret_cast<const u8*>(seg[1]) + (i64)r0 * 16 + 4 * j;
      const u8* pd = reinterpret_cast<const u8*>(seg[2]) + (i64)r0 * 4;
      const i64 sq = (i64)N * 128, ss = (i64)N * 16, sdm = (i64)N * 4;
#pragma unroll 2
      for (int b = 0; b < nb; ++b) {
        int4 xa[T], xb[T];
        float4 rc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          xa[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + plo);
          xb[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + phi);
          rc[t] = sxr[(t * nb + b) * 8 + L];
        }
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
          const uint4 q = __ldg(reinterpret_cast<const uint4*>(pq + 512 * i));
          const u32 w = __ldg(reinterpret_cast<const u32*>(ps + 64 * i));
          const float2 dm = __half22float2(__ldg(reinterpret_cast<const half2*>(pd + 16 * i)));
          const float d0 = dm.x * ubyte_f(w, 0), d1 = dm.x * 0.0625f * ubyte_f(w, 1);
          const float m0 = dm.y * ubyte_f(w, 2), m1 = dm.y * ubyte_f(w, 3);
          const int l0 = q.x & M, l1 = q.y & M, l2 = q.z & M, l3 = q.w & M;
          const int h0 = q.x & MH, h1 = q.y & MH, h2 = q.z & MH, h3 = q.w & MH;
#pragma unroll
          for (int t = 0; t < T; ++t) {
            int dl = dp4a(l0, xa[t].x, 0); dl = dp4a(l1, xa[t].y, dl); dl = dp4a(l2, xa[t].z, dl); dl = dp4a(l3, xa[t].w, dl);
            int dh = dp4a_us(h0, xb[t].x, 0); dh = dp4a_us(h1, xb[t].y, dh); dh = dp4a_us(h2, xb[t].z, dh); dh = dp4a_us(h3, xb[t].w, dh);
            acc[i][t] += d0 * rc[t].x * i2f(dl) + d1 * rc[t].y * i2f(dh) - m0 * rc[t].z - m1 * rc[t].w;
          }
        }
        pq += sq; ps += ss; pd += sdm;
      }
    } else if (qt == 14) {
      const u8* pl = reinterpret_cast<const u8*>(seg[0]) + (i64)r0 * 128 + 16 * L;
      const u8* ph = reinterpret_cast<const u8*>(seg[1]) + (i64)r0 * 64 + 8 * L;
      const u8* psc = reinterpret_cast<const u8*>(seg[2]) + (i64)r0 * 16 + 2 * L;
      const u8* pdd = reinterpret_cast<const u8*>(seg[3]) + (i64)r0 * 2;
      const i64 sl = (i64)N * 128, sh = (i64)N * 64, ssc = (i64)N * 16, sdd = (i64)N * 2;
#pragma unroll 2
      for (int b = 0; b < nb; ++b) {
        int4 xa[T], xb[T];
        float4 rc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          xa[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + plo);
          xb[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + phi);
          rc[t] = sxr[(t * nb + b) * 8 + L];
        }
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
          const uint4 q = __ldg(reinterpret_cast<const uint4*>(pl + 512 * i));
          const uint2 qhv = __ldg(reinterpret_cast<const uint2*>(ph + 256 * i));
          const u32 scw = __ldg(reinterpret_cast<const u16*>(psc + 64 * i));
          const float dd = __half2float(__ldg(reinterpret_cast<const half*>(pdd + 8 * i)));
          const float s0 = dd * sbyte_f(scw, 0), s1 = dd * sbyte_f(scw, 1);
          const int l0 = (q.x & M) | ((qhv.x << 4) & H), l1 = (q.y & M) | ((qhv.x << 2) & H);
          const int l2 = (q.z & M) | ((qhv.y << 4) & H), l3 = (q.w & M) | ((qhv.y << 2) & H);
          const int h0 = ((q.x >> 4) & M) | (qhv.x & H), h1 = ((q.y >> 4) & M) | ((qhv.x >> 2) & H);
          const int h2 = ((q.z >> 4) & M) | (qhv.y & H), h3 = ((q.w >> 4) & M) | ((qhv.y >> 2) & H);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            int e0 = dp4a(l0, xa[t].x, 0); e0 = dp4a(l1, xa[t].y, e0); e0 = dp4a(l2, xa[t].z, e0); e0 = dp4a(l3, xa[t].w, e0);
            int e1 = dp4a(h0, xb[t].x, 0); e1 = dp4a(h1, xb[t].y, e1); e1 = dp4a(h2, xb[t].z, e1); e1 = dp4a(h3, xb[t].w, e1);
            acc[i][t] += s0 * (rc[t].x * i2f(e0) - 32.f * rc[t].z) + s1 * (rc[t].y * i2f(e1) - 32.f * rc[t].w);
          }
        }
        pl += sl; ph += sh; psc += ssc; pdd += sdd;
      }
    } else if (qt == 23) {
      const u32* pq = reinterpret_cast<const u32*>(seg[0]) + (i64)r0 * 32 + 4 * L;
      const uint2* ph = reinterpret_cast<const uint2*>(seg[1]) + r0;
      const i64 sq = (i64)N * 32;
      const int jsh = 16 + 12 * j, hsh = jsh & 31;          // this lane pair's scale field in the record
      const bool hiw = jsh >= 32;
#pragma unroll 2
      for (int b = 0; b < nb; ++b) {
        int4 xa[T], xb[T];
        float4 rc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          xa[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + plo);
          xb[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + phi);
          rc[t] = sxr[(t * nb + b) * 8 + L];
        }
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
          const uint4 q = __ldg(reinterpret_cast<const uint4*>(pq + 128 * i));
          const uint2 hr = __ldg(ph + 4 * i);
          const float dd = __low2float(*reinterpret_cast<const half2*>(&hr.x));
          const u32 x = hiw ? (hr.y >> hsh) : __funnelshift_r(hr.x, hr.y, hsh);
          // 6-bit scales as floats via the exponent trick (2^23 + v), minus 2^23 + 32 -> ls - 32 (exact)
          const float s0 = dd * (__int_as_float((x & 63u) | 0x4B000000u) - 8388640.f);
          const float s1 = dd * (__int_as_float(((x >> 6) & 63u) | 0x4B000000u) - 8388640.f);
          const u32 w[4] = {q.x, q.y, q.z, q.w};
          int la[4], lb[4], ha[4], hb[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const u32 wf = w[m] ^ 0x88888888u;
            la[m] = (int)prmt(IQ4_T0, IQ4_T1, w[m]);
            lb[m] = (int)prmt(IQ4_U0, IQ4_U1, wf);
            ha[m] = (int)prmt(IQ4_T0, IQ4_T1, w[m] >> 16);
            hb[m] = (int)prmt(IQ4_U0, IQ4_U1, wf >> 16);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const int xl[4] = {xa[t].x, xa[t].y, xa[t].z, xa[t].w}, xh[4] = {xb[t].x, xb[t].y, xb[t].z, xb[t].w};
            int e0 = 0, e1 = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              e0 = dp4a(la[m], xl[m], e0); e0 = dp4a(lb[m], xl[m], e0);
              e1 = dp4a(ha[m], xh[m], e1); e1 = dp4a(hb[m], xh[m], e1);
            }
            acc[i][t] += s0 * rc[t].x * __int2float_rn(e0) + s1 * rc[t].y * __int2float_rn(e1);
          }
        }
        pq += sq; ph += N;
      }
    } else {   // Q8_0
      const u8* pq = reinterpret_cast<const u8*>(seg[0]) + (i64)r0 * 256 + 32 * L;
      const u8* pd = reinterpret_cast<const u8*>(seg[1]) + (i64)r0 * 16 + 4 * j;
      const i64 sq = (i64)N * 256, sd = (i64)N * 16;
#pragma unroll 2
      for (int b = 0; b < nb; ++b) {
        int4 xa[T], xb[T];
        float4 rc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          xa[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + plo);
          xb[t] = *reinterpret_cast<const int4*>(sxq + t * KP + 320 * b + phi);
          rc[t] = sxr[(t * nb + b) * 8 + L];
        }
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
          const uint4 qa = __ldg(reinterpret_cast<const uint4*>(pq + 1024 * i));
          const uint4 qb = __ldg(reinterpret_cast<const uint4*>(pq + 1024 * i + 16));
          const float2 dd = __half22float2(__ldg(reinterpret_cast<const half2*>(pd + 64 * i)));
#pragma unroll
          for (int t = 0; t < T; ++t) {
            int e0 = dp4a(qa.x, xa[t].x, 0); e0 = dp4a(qa.y, xa[t].y, e0); e0 = dp4a(qa.z, xa[t].z, e0); e0 = dp4a(qa.w, xa[t].w, e0);
            int e1 = dp4a(qb.x, xb[t].x, 0); e1 = dp4a(qb.y, xb[t].y, e1); e1 = dp4a(qb.z, xb[t].z, e1); e1 = dp4a(qb.w, xb[t].w, e1);
            acc[i][t] += dd.x * rc[t].x * i2f(e0) + dd.y * rc[t].y * i2f(e1);
          }
        }
        pq += sq; pd += sd;
      }
    }
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) {
        float v = acc[i][t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        if (L == 0) {
          float* o = reinterpret_cast<float*>(seg[4]) + (i64)t * seg[5] + r0 + 4 * i;
          *o = (seg[9] ? *o : 0.f) + v;
        }
      }
  }
}

#define GEMV_MINB(T) ((T) == 1 ? 4 : ((T) == 2 ? 3 : 2))
#define GEMV_ENTRY(T, R) \
extern "C" __global__ void __launch_bounds__(256, GEMV_MINB(T)) gemv_t##T##_p##R(const i64* __restrict__ table, int nseg, \
    int total_rows, int K, const i8* __restrict__ xq, const float4* __restrict__ xr) { \
  gemv_body<T, R>(table, nseg, total_rows, K, xq, xr); }
#define GEMV_RPL(T) GEMV_ENTRY(T, 1) GEMV_ENTRY(T, 2) GEMV_ENTRY(T, 4)
GEMV_RPL(1)
GEMV_RPL(2)
GEMV_RPL(3)
GEMV_RPL(4)
// 512-thread blocks for activations so wide that one block fills an SM's shared memory (e.g. K = 17408
// at T = 2): the SM still gets 16 warps to keep loads in flight
#define GEMV_ENTRY_B512(T, R) \
extern "C" __global__ void __launch_bounds__(512, 1) gemv_t##T##_p##R##_b512(const i64* __restrict__ table, int nseg, \
    int total_rows, int K, const i8* __restrict__ xq, const float4* __restrict__ xr) { \
  gemv_body<T, R>(table, nseg, total_rows, K, xq, xr); }
GEMV_ENTRY_B512(1, 2)
GEMV_ENTRY_B512(2, 2)
GEMV_ENTRY_B512(3, 2)
GEMV_ENTRY_B512(4, 2)

// ------------------------------------------------------------------ dequant
// Q4R / Q6R / I4R / Q8R rows [row0, row0 + nrows) -> row-major [nrows][K] (fp16 for cuBLAS prefill, fp32 for
// tests).  grid = (ceil(nrows / 8), nb), block = 256: warp w of block x handles the super-block of row
// row0 + 8x + w at column b; lane l writes weights 8l..8l+7 (one 16-byte fp16 store).
template <typename OUT>
__device__ __forceinline__ void store8(OUT* o, const float* v);
template <>
__device__ __forceinline__ void store8<half>(half* o, const float* v) {
  uint4 u;
  half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
  u.x = *reinterpret_cast<u32*>(&h0); u.y = *reinterpret_cast<u32*>(&h1);
  u.z = *reinterpret_cast<u32*>(&h2); u.w = *reinterpret_cast<u32*>(&h3);
  *reinterpret_cast<uint4*>(o) = u;
}
template <>
__device__ __forceinline__ void store8<float>(float* o, const float* v) {
  reinterpret_cast<float4*>(o)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(o)[1] = make_float4(v[4], v[5], v[6], v[7]);
}
#define DEQ_ROW() \
  const int row = row0 + blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, l = threadIdx.x & 31; \
  if (row >= row0 + nrows) return; \
  const i64 sb = (i64)b * N + row; \
  OUT* dst = out + (i64)(row - row0) * nb * 256 + 256 * b + 8 * l;

template <typename OUT>
__device__ __forceinline__ void deq_q4r_body(const u8* __restrict__ qs, const u32* __restrict__ sm,
    const u32* __restrict__ dm, int N, int nb, int row0, int nrows, OUT* __restrict__ out) {
  DEQ_ROW()
  const int j = l >> 3, hi = (l >> 2) & 1, o = (l & 3) * 8;    // weights 64j + 32hi + o .. +7
  const uint2 q = *reinterpret_cast<const uint2*>(qs + sb * 128 + 32 * j + o);
  const u32 w = sm[sb * 4 + j];
  const float2 d = __half22float2(*reinterpret_cast<const half2*>(dm + sb));
  const float sc = d.x * (float)((w >> (8 * hi)) & 0xff), mn = d.y * (float)((w >> (16 + 8 * hi)) & 0xff);
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const u32 byte = ((e < 4 ? q.x : q.y) >> (8 * (e & 3))) & 0xff;
    v[e] = sc * (float)(hi ? (byte >> 4) : (byte & 15)) - mn;
  }
  store8<OUT>(dst, v);
}
template <typename OUT>
__device__ __forceinline__ void deq_q6r_body(const u8* __restrict__ ql, const u8* __restrict__ qh,
    const i8* __restrict__ sc, const half* __restrict__ dd, int N, int nb, int row0, int nrows, OUT* __restrict__ out) {
  DEQ_ROW()
  // weights w = 8l .. 8l+7: w = 64j + 32hi + 16h + k  ->  Q6R lane L = 2j + h, k = k0 .. k0+7
  const int j = l >> 3, hi = (l >> 2) & 1, h = (l >> 1) & 1, k0 = (l & 1) * 8, L = 2 * j + h;
  const uint2 q = *reinterpret_cast<const uint2*>(ql + sb * 128 + 16 * L + k0);
  const u32 qhw = *reinterpret_cast<const u32*>(qh + sb * 64 + 8 * L + 4 * (k0 >> 3));
  const float s = __half2float(dd[sb]) * (float)sc[sb * 16 + 2 * L + hi];
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const u32 byte = ((e < 4 ? q.x : q.y) >> (8 * (e & 3))) & 0xff;
    const int odd = e >> 2, bb = e & 3;                        // k = 8u + 4odd + bb
    const u32 hb = (qhw >> (8 * bb)) & 0xff;
    const int lo4 = hi ? (int)(byte >> 4) : (int)(byte & 15);
    const int hi2 = (int)((hb >> (2 * odd + 4 * hi)) & 3);
    v[e] = s * (float)((lo4 | (hi2 << 4)) - 32);
  }
  store8<OUT>(dst, v);
}
template <typename OUT>
__device__ __forceinline__ void deq_i4r_body(const u32* __restrict__ qs, const uint2* __restrict__ hs,
    int N, int nb, int row0, int nrows, OUT* __restrict__ out) {
  DEQ_ROW()
  // weights w = 8l .. 8l+7 lie in 32-block ib = l / 4 = 2j + hi, at 16h + k, k = k0 .. k0+7 -> I4R lane
  // L = 2j + h, words k0/4 and k0/4 + 1, nibbles 0..3 (lo block) or 4..7 (hi block)
  const int ib = l >> 2, j = ib >> 1, hi = ib & 1, h = (l >> 1) & 1, k0 = (l & 1) * 8, L = 2 * j + h;
  const uint2 q = *reinterpret_cast<const uint2*>(qs + sb * 32 + 4 * L + (k0 >> 2));
  const uint2 hr = hs[sb];
  const int fs = 16 + 6 * ib;
  const u32 x = fs >= 32 ? (hr.y >> (fs - 32)) : __funnelshift_r(hr.x, hr.y, fs);
  const float s = __low2float(*reinterpret_cast<const half2*>(&hr.x)) * (float)((int)(x & 63u) - 32);
  float v[8];
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const u32 sel = (w ? q.y : q.x) >> (16 * hi);
    const u32 a = prmt(IQ4_T0, IQ4_T1, sel), b = prmt(IQ4_U0, IQ4_U1, sel ^ 0x8888u);
#pragma unroll
    for (int e = 0; e < 4; ++e)
      v[4 * w + e] = s * (float)((int)(signed char)((a >> (8 * e)) & 0xffu) + (int)(signed char)((b >> (8 * e)) & 0xffu));
  }
  store8<OUT>(dst, v);
}
template <typename OUT>
__device__ __forceinline__ void deq_q8r_body(const u8* __restrict__ qs, const half* __restrict__ dd, int N, int nb,
    int row0, int nrows, OUT* __restrict__ out) {
  DEQ_ROW()
  const int ib = l >> 2, j = ib >> 1, hi = ib & 1, h = (l >> 1) & 1, k0 = (l & 1) * 8, L = 2 * j + h;
  const uint2 q = *reinterpret_cast<const uint2*>(qs + sb * 256 + 32 * L + 16 * hi + k0);
  const float s = __half2float(dd[sb * 8 + ib]);
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] = s * (float)(i8)(((e < 4 ? q.x : q.y) >> (8 * (e & 3))) & 0xff);
  store8<OUT>(dst, v);
}
#define DEQ_ARGS int N, int nb, int row0, int nrows
#define DEQ_PASS N, nb, row0, nrows
extern "C" __global__ void __launch_bounds__(256) deq_q4r_f16(const u8* qs, const u32* sm, const u32* dm, DEQ_ARGS, half* out) { deq_q4r_body<half>(qs, sm, dm, DEQ_PASS, out); }
extern "C" __global__ void __launch_bounds__(256) deq_q4r_f32(const u8* qs, const u32* sm, const u32* dm, DEQ_ARGS, float* out) { deq_q4r_body<float>(qs, sm, dm, DEQ_PASS, out); }
extern "C" __global__ void __launch_bounds__(256) deq_q6r_f16(const u8* ql, const u8* qh, const i8* sc, const half* dd, DEQ_ARGS, half* out) { deq_q6r_body<half>(ql, qh, sc, dd, DEQ_PASS, out); }
extern "C" __global__ void __launch_bounds__(256) deq_q6r_f32(const u8* ql, const u8* qh, const i8* sc, const half* dd, DEQ_ARGS, float* out) { deq_q6r_body<float>(ql, qh, sc, dd, DEQ_PASS, out); }
extern "C" __global__ void __launch_bounds__(256) deq_i4r_f16(const u32* qs, const uint2* hs, DEQ_ARGS, half* out) { deq_i4r_body<half>(qs, hs, DEQ_PASS, out); }
extern "C" __global__ void __launch_bounds__(256) deq_i4r_f32(const u32* qs, const uint2* hs, DEQ_ARGS, float* out) { deq_i4r_body<float>(qs, hs, DEQ_PASS, out); }
extern "C" __global__ void __launch_bounds__(256) deq_q8r_f16(const u8* qs, const half* dd, DEQ_ARGS, half* out) { deq_q8r_body<half>(qs, dd, DEQ_PASS, out); }
extern "C" __global__ void __launch_bounds__(256) deq_q8r_f32(const u8* qs, const half* dd, DEQ_ARGS, float* out) { deq_q8r_body<float>(qs, dd, DEQ_PASS, out); }

// raw Q4_K rows gathered by token id -> fp32 (embedding lookup); grid = n tokens, block = 256
extern "C" __global__ void embed_q4k(const u8* __restrict__ w, const i64* __restrict__ ids, int K,
    float* __restrict__ out) {
  const int t = blockIdx.x;
  const i64 row = ids[t];
  const int nb = K / 256;
  for (int u = threadIdx.x; u < nb * 128; u += blockDim.x) {
    const int b = u >> 7, byte = u & 127, j = byte >> 5, l = byte & 31;
    const u8* blk = w + (row * nb + b) * 144;
    int sc0, m0, sc1, m1;
    q4k_scale_min(blk + 4, 2 * j, sc0, m0);
    q4k_scale_min(blk + 4, 2 * j + 1, sc1, m1);
    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(blk));
    const u8 q = blk[16 + byte];
    float* o = out + (i64)t * K + 256 * b + 64 * j;
    o[l] = dm.x * sc0 * (float)(q & 15) - dm.y * m0;
    o[32 + l] = dm.x * sc1 * (float)(q >> 4) - dm.y * m1;
  }
}
"""

GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_IQ4_XS = 23
QTYPES = {GGML_Q8_0: "Q8_0", GGML_Q4_K: "Q4_K", GGML_Q6_K: "Q6_K", GGML_IQ4_XS: "IQ4_XS"}
RAW_BLOCK_BYTES = {GGML_Q8_0: 272, GGML_Q4_K: 144, GGML_Q6_K: 210, GGML_IQ4_XS: 136}   # per 256 weights
SEG_FIELDS = 10
MAX_SEG = 4

_MODULE = None
_FUNCS: dict[str, object] = {}
_STREAMS: dict[int, object] = {}
_SMEM_SET: dict[str, int] = {}
_EXTRA_SOURCES: list[str] = []


def _cp():
    import cupy as cp

    return cp


def register_source(src: str) -> None:
    """Add more CUDA code to the module (compiled once, on first use)."""
    if _MODULE is not None:
        raise RuntimeError("kernel module already compiled")
    if src not in _EXTRA_SOURCES:
        _EXTRA_SOURCES.append(src)


def module():
    global _MODULE
    if _MODULE is None:
        cp = _cp()
        code = _SRC + "\n".join(_EXTRA_SOURCES)
        _MODULE = cp.RawModule(code=code, options=("--std=c++17",))
    return _MODULE


def func(name: str):
    fn = _FUNCS.get(name)
    if fn is None:
        fn = module().get_function(name)
        _FUNCS[name] = fn
    return fn


def _stream():
    handle = torch.cuda.current_stream().cuda_stream
    stream = _STREAMS.get(handle)
    if stream is None:
        cp = _cp()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            stream = _STREAMS[handle] = cp.cuda.ExternalStream(handle)
    return stream


def ptr(t: torch.Tensor | None) -> np.uint64:
    return np.uint64(0 if t is None else t.data_ptr())


_p = ptr


PROFILE: list | None = None     # set to a list to record (name, start, end) CUDA events per launch


def launch(name: str, grid, block, args, shared_mem: int = 0, tag: str | None = None) -> None:
    fn = func(name)
    if PROFILE is not None:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    if shared_mem and _SMEM_SET.get(name, 0) < shared_mem:   # static + dynamic may pass 48 KB
        fn.max_dynamic_shared_size_bytes = shared_mem
        _SMEM_SET[name] = shared_mem
    with _stream():
        fn(grid if isinstance(grid, tuple) else (grid,), block if isinstance(block, tuple) else (block,),
           args, shared_mem=shared_mem)
    if PROFILE is not None:
        end.record()
        PROFILE.append((tag or name, start, end))


# ---------------------------------------------------------------- weights
class QTensor:
    """One GGUF matrix on the GPU in the GEMV layout (Q4R / Q6R / I4R / Q8R).

    ``rows`` x ``cols`` in torch's ``[out, in]`` order (``cols`` = GGUF ne0).
    """

    def __init__(self, qtype: int, rows: int, cols: int, parts: dict[str, torch.Tensor], name: str = ""):
        if cols % 256:
            raise ValueError(f"K={cols} is not a multiple of 256")
        self.name = name
        self.qtype = qtype
        self.rows = rows
        self.cols = cols
        self.parts = parts

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.parts.values())

    @property
    def device(self) -> torch.device:
        return next(iter(self.parts.values())).device

    @staticmethod
    def layout(qtype: int, rows: int, cols: int) -> list[tuple[str, int, torch.dtype]]:
        """(part, elements, dtype) of the GEMV layout."""
        nsb = rows * (cols // 256)
        if qtype == GGML_Q4_K:
            return [("qs", nsb * 128, torch.uint8), ("sm", nsb * 4, torch.int32), ("dm", nsb, torch.int32)]
        if qtype == GGML_Q6_K:
            return [("ql", nsb * 128, torch.uint8), ("qh", nsb * 64, torch.uint8), ("sc", nsb * 16, torch.int8),
                    ("d", nsb, torch.float16)]
        if qtype == GGML_IQ4_XS:
            return [("qs", nsb * 32, torch.int32), ("hs", nsb * 2, torch.int32)]
        if qtype == GGML_Q8_0:
            return [("qs", nsb * 256, torch.uint8), ("d", nsb * 8, torch.float16)]
        raise NotImplementedError(f"GGML type {qtype} not supported by the fast path")

    @staticmethod
    def alloc_bytes(qtype: int, rows: int, cols: int) -> int:
        """Bytes :meth:`alloc` takes from an arena (parts 256-byte aligned)."""
        return sum(-(-n * dt.itemsize // 256) * 256 for _, n, dt in QTensor.layout(qtype, rows, cols))

    @classmethod
    def alloc(cls, qtype: int, rows: int, cols: int, device, arena: "Arena | None" = None) -> "QTensor":
        """Uninitialized GEMV-layout storage (in ``arena`` if given); fill it with :meth:`repack`."""
        parts = {}
        for part, n, dt in cls.layout(qtype, rows, cols):
            parts[part] = arena.take(n, dt) if arena is not None else torch.empty(n, dtype=dt, device=device)
        return cls(qtype, rows, cols, parts)

    @property
    def raw_row_bytes(self) -> int:
        return self.cols // 256 * RAW_BLOCK_BYTES[self.qtype]

    def repack(self, raw: torch.Tensor, row0: int = 0, nrows: int | None = None) -> None:
        """Convert raw GGUF rows ``row0 .. row0 + nrows`` (uint8 CUDA tensor starting at row0) into place."""
        nrows = self.rows - row0 if nrows is None else nrows
        nb = self.cols // 256
        if raw.numel() < nrows * self.raw_row_bytes:
            raise ValueError(f"{QTYPES[self.qtype]} byte count mismatch")
        grid = max(1, min(4096, (nrows * nb + 255) // 256))
        dims = (ptr(raw), np.int32(self.rows), np.int32(nb), np.int32(row0), np.int32(nrows))
        p = self.parts
        if self.qtype == GGML_Q4_K:
            launch("repack_q4r", grid, 256, dims + (ptr(p["qs"]), ptr(p["sm"]), ptr(p["dm"])))
        elif self.qtype == GGML_Q6_K:
            launch("repack_q6r", grid, 256, dims + (ptr(p["ql"]), ptr(p["qh"]), ptr(p["sc"]), ptr(p["d"])))
        elif self.qtype == GGML_IQ4_XS:
            launch("repack_i4r", grid, 256, dims + (ptr(p["qs"]), ptr(p["hs"])))
        else:
            launch("repack_q8r", grid, 256, dims + (ptr(p["qs"]), ptr(p["d"])))

    @classmethod
    def from_raw(cls, qtype: int, rows: int, cols: int, raw: torch.Tensor) -> "QTensor":
        """``raw``: uint8 CUDA tensor with the tensor's GGUF bytes (freed by the caller)."""
        if cols % 256:
            raise ValueError(f"K={cols} is not a multiple of 256")
        if qtype in RAW_BLOCK_BYTES and raw.numel() != rows * (cols // 256) * RAW_BLOCK_BYTES[qtype]:
            raise ValueError(f"{QTYPES[qtype]} byte count mismatch")
        qt = cls.alloc(qtype, rows, cols, raw.device)
        qt.repack(raw)
        return qt

    def seg_fields(self, out: torch.Tensor, ld_out: int, row0: int, accumulate: bool) -> list[int]:
        p = self.parts
        if self.qtype == GGML_Q4_K:
            a, b, c, d = p["qs"].data_ptr(), p["sm"].data_ptr(), p["dm"].data_ptr(), 0
        elif self.qtype == GGML_Q6_K:
            a, b, c, d = p["ql"].data_ptr(), p["qh"].data_ptr(), p["sc"].data_ptr(), p["d"].data_ptr()
        elif self.qtype == GGML_IQ4_XS:
            a, b, c, d = p["qs"].data_ptr(), p["hs"].data_ptr(), 0, 0
        else:
            a, b, c, d = p["qs"].data_ptr(), p["d"].data_ptr(), 0, 0
        return [a, b, c, d, out.data_ptr(), int(ld_out), self.rows, int(row0), self.qtype, int(accumulate)]

    def dequant(self, out: torch.Tensor | None = None, dtype=torch.float16, row0: int = 0,
                nrows: int | None = None) -> torch.Tensor:
        """Rows ``row0 .. row0 + nrows`` as a row-major ``[nrows, cols]`` matrix."""
        nrows = self.rows - row0 if nrows is None else nrows
        if out is None:
            out = torch.empty(nrows, self.cols, dtype=dtype, device=self.device)
        suffix = "f16" if out.dtype == torch.float16 else "f32"
        nb = self.cols // 256
        grid = ((nrows + 7) // 8, nb)
        dims = (np.int32(self.rows), np.int32(nb), np.int32(row0), np.int32(nrows), ptr(out))
        p = self.parts
        if self.qtype == GGML_Q4_K:
            launch(f"deq_q4r_{suffix}", grid, 256, (ptr(p["qs"]), ptr(p["sm"]), ptr(p["dm"])) + dims)
        elif self.qtype == GGML_Q6_K:
            launch(f"deq_q6r_{suffix}", grid, 256, (ptr(p["ql"]), ptr(p["qh"]), ptr(p["sc"]), ptr(p["d"])) + dims)
        elif self.qtype == GGML_IQ4_XS:
            launch(f"deq_i4r_{suffix}", grid, 256, (ptr(p["qs"]), ptr(p["hs"])) + dims)
        else:
            launch(f"deq_q8r_{suffix}", grid, 256, (ptr(p["qs"]), ptr(p["d"])) + dims)
        return out


class Arena:
    """One device allocation carved into tensors (load-time weights: no allocator fragmentation)."""

    def __init__(self, nbytes: int, device):
        self.buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.used = 0

    def take(self, n: int, dtype: torch.dtype) -> torch.Tensor:
        nbytes = n * dtype.itemsize
        if self.used + nbytes > self.buf.numel():
            raise RuntimeError("weight arena too small")
        t = self.buf[self.used:self.used + nbytes].view(dtype)
        self.used += -(-nbytes // 256) * 256
        return t


# ---------------------------------------------------------------- activations
class Act8:
    """A8 activation buffers for up to ``T`` tokens of width ``K``."""

    def __init__(self, T: int, K: int, device):
        if K % 256:
            raise ValueError("K must be a multiple of 256")
        self.T, self.K = T, K
        self.KP = K + K // 4
        self.q = torch.zeros(T, self.KP, dtype=torch.int8, device=device)
        self.r = torch.zeros(T, K // 256 * 8 * 4, dtype=torch.float32, device=device)

    def dequant(self, n: int | None = None) -> torch.Tensor:
        """Back to fp32 ``[n, K]`` (tests / debugging)."""
        n = self.T if n is None else n
        idx = torch.arange(self.K, device=self.q.device)
        q = self.q[:n, idx + 32 * (idx >> 7)].float()
        rec = self.r[:n].view(n, self.K // 256, 4, 2, 4)[:, :, :, 0, :2]   # (b, j, h=0, [d_lo, d_hi])
        d = rec.reshape(n, self.K // 32)
        return (q.view(n, self.K // 32, 32) * d[:, :, None]).view(n, self.K)


def quant_a8(x: torch.Tensor, act: Act8, *, n: int | None = None, norm_w: torch.Tensor | None = None,
             eps: float = 1e-6, x2: torch.Tensor | None = None) -> None:
    """Quantize rows of ``x`` (fp32 ``[n, K]``) into ``act``; optional RMSNorm or SwiGLU."""
    n = x.shape[0] if n is None else n
    K = x.shape[-1]
    if K % 1024:
        raise ValueError("quant_a8 needs K % 1024 == 0")
    mode = 1 if norm_w is not None else (2 if x2 is not None else 0)
    launch("quant_a8", (K // 1024, n), 256, (ptr(x), ptr(x2), ptr(norm_w), np.float32(eps), np.int32(K),
                                             np.int32(mode), np.int64(x.stride(0)), ptr(act.q), ptr(act.r)))


def default_rows_per_lane(n_tokens: int) -> int:
    return 2


_OCC: dict[tuple[str, int, int], int] = {}
_MAX_SMEM: dict[int, int] = {}


def max_dynamic_smem(device) -> int:
    """Largest dynamic shared memory a block may request on ``device`` (opt-in limit minus the
    GEMV's static table)."""
    idx = torch.device(device).index or 0
    if idx not in _MAX_SMEM:
        cp = _cp()
        _MAX_SMEM[idx] = int(cp.cuda.Device(idx).attributes["MaxSharedMemoryPerBlockOptin"]) - MAX_SEG * SEG_FIELDS * 8
    return _MAX_SMEM[idx]


def resident_blocks(kernel: str, block: int, smem: int) -> int:
    """Blocks of ``kernel`` that fit on one SM (registers, shared memory, threads)."""
    key = (kernel, block, smem)
    if key not in _OCC:
        from cupy_backends.cuda.api import driver

        fn = func(kernel)
        if smem and _SMEM_SET.get(kernel, 0) < smem:
            fn.max_dynamic_shared_size_bytes = smem
            _SMEM_SET[kernel] = smem
        _OCC[key] = max(1, int(driver.occupancyMaxActiveBlocksPerMultiprocessor(fn.kernel.ptr, block, smem)))
    return _OCC[key]


class GemvPlan:
    """A fixed multi-matrix GEMV: same A8 input, up to 4 weights, fixed outputs."""

    def __init__(self, items: list[tuple[QTensor, torch.Tensor, bool]], act: Act8, n_tokens: int,
                 n_sm: int | None = None, rows_per_lane: int | None = None, grid: int | None = None):
        if not 1 <= len(items) <= MAX_SEG:
            raise ValueError("1..4 matrices per GEMV")
        if not 1 <= n_tokens <= 4 or n_tokens > act.T:
            raise ValueError("1..4 tokens per GEMV")
        self.rows_per_lane = rows_per_lane or default_rows_per_lane(n_tokens)
        gr = 4 * self.rows_per_lane
        K = items[0][0].cols
        fields: list[int] = []
        row0 = 0
        for qt, out, acc in items:
            if qt.cols != K:
                raise ValueError("all matrices of one GEMV need the same K")
            if qt.rows % gr:
                raise ValueError(f"GEMV rows must be a multiple of {gr}")
            ld = out.stride(0) if out.dim() == 2 else qt.rows
            fields += qt.seg_fields(out, ld, row0, acc)
            row0 += qt.rows
        if K != act.K:
            raise ValueError("activation width does not match the weights")
        self.items = items
        self.table = torch.tensor(fields, dtype=torch.int64, device=act.q.device)
        self.nseg = len(items)
        self.total_rows = row0
        self.K = K
        self.T = n_tokens
        self.act = act
        if n_sm is None:
            n_sm = torch.cuda.get_device_properties(act.q.device).multi_processor_count
        self.smem = n_tokens * act.KP + n_tokens * (K // 256) * 8 * 16
        if self.smem > max_dynamic_smem(act.q.device):
            raise ValueError(f"GEMV activations of {n_tokens} x {K} need {self.smem} B of shared memory")
        self.kernel = f"gemv_t{self.T}_p{self.rows_per_lane}"
        self.threads = 256
        if self.rows_per_lane == 2 and resident_blocks(self.kernel, 256, self.smem) < 2:
            self.kernel += "_b512"        # one block per SM: make it 16 warps instead of 8
            self.threads = 512
        groups = self.total_rows // gr
        full = n_sm * resident_blocks(self.kernel, self.threads, self.smem)
        self.grid = grid or max(1, min(full, -(-groups // (self.threads // 32))))
        self.tag = "gemv[" + "+".join((qt.name.split(".")[-2] if qt.name else "?") for qt, _, _ in items) + "]"

    def __call__(self) -> None:
        a = self.act
        launch(self.kernel, self.grid, self.threads,
               (ptr(self.table), np.int32(self.nseg), np.int32(self.total_rows), np.int32(self.K),
                ptr(a.q), ptr(a.r)), shared_mem=self.smem, tag=self.tag)
