"""Fused per-layer CUDA kernels of the fast Qwen3.5 decode path.

* ``gdn_step``   gated delta-net (linear attention) for 1..4 tokens: causal
  conv1d update + SiLU, q/k L2 norm, gates, delta-rule recurrence with the
  128x128 state of a head in registers, gated RMSNorm * SiLU(z), and int8
  quantization of the result for ``ssm_out`` (A8 format).
* ``attn_prep``  full attention: per-head RMSNorm of q/k, partial NEOX RoPE,
  K/V written into the cache (fp16, or int8 + a scale per 32 values) at the
  device-side position.
* ``attn_decode`` / ``attn_combine``  split-K attention over the cache for up to
  4 query tokens (GQA groups of 4 or 6), then sigmoid output gate + A8 quant.

Shapes come from the model (``GdnShape`` / ``AttnShape``): Qwen3.5-9B has 16 key /
32 value delta-net heads and 16 q / 4 kv attention heads, Qwen3.8-27B 16 / 48 and
24 / 4.  Head sizes are fixed (128 for the delta-net, 256 for attention).

Recurrent state rotates between slots: a step reads slot ``ctl[0] % NSS`` (conv
history: ``% NSC``) and writes the state after token ``t`` to slot
``(ctl[0] + 1 + t) % NSS``, so a rejected draft token costs nothing to roll back;
``ctl[0]`` counts modulo ``lcm(NSS, NSC)``.  Two delta-net state slots suffice
for 2-token steps (a block reads its head's state before writing it); the q/k
conv history is shared by the value heads of a key head, so it keeps 3 slots.
Positions live in device memory (``ctl[1]``), so one captured CUDA graph serves
every step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import kernels as K

SRC = r"""
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// ================================================================== gated delta-net
// grid = NV value heads, block = 128 (thread = value column v); NK key heads, value head h reads key
// head h % NK (llama.cpp's qwen35 conversion orders the value heads so that q/k tile across them).
// qkv  [T][C] fp32, C = 256 NK + 128 NV: q (NK x 128) | k (NK x 128) | v (NV x 128)
// S    [NSS][NV][128 k][128 v] fp32     conv [NSC][3][C] fp32 (oldest first)
template <int T>
__device__ __forceinline__ void gdn_body(const float* __restrict__ qkv, const float* __restrict__ z,
    const float* __restrict__ braw, const float* __restrict__ araw, const float* __restrict__ convw,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
    float eps, float* __restrict__ S, float* __restrict__ conv, const int* __restrict__ ctl, int NK, int NSS,
    int NSC, i8* __restrict__ oq, float4* __restrict__ orr) {
  const int NV = gridDim.x, C = 256 * NK + 128 * NV, KV = 128 * NV;
  const int h = blockIdx.x, kh = h % NK, v = threadIdx.x, lane = v & 31, warp = v >> 5;
  __shared__ float sq[128], sk[128], red[8], sdd[4], shs[8];
  const int cyc = ctl[0];
  const i64 HS = 128 * 128;
  const float* Sin = S + ((i64)(cyc % NSS) * NV + h) * HS;
  float s[128];
#pragma unroll
  for (int k = 0; k < 128; ++k) s[k] = Sin[k * 128 + v];
  const int cq = 128 * kh + v, ck = 128 * NK + 128 * kh + v, cv = 256 * NK + 128 * h + v;
  const float* cin = conv + (i64)(cyc % NSC) * 3 * C;
  float hq0 = cin[cq], hq1 = cin[C + cq], hq2 = cin[2 * C + cq];
  float hk0 = cin[ck], hk1 = cin[C + ck], hk2 = cin[2 * C + ck];
  float hv0 = cin[cv], hv1 = cin[C + cv], hv2 = cin[2 * C + cv];
  const float4 wq = reinterpret_cast<const float4*>(convw)[cq];
  const float4 wk = reinterpret_cast<const float4*>(convw)[ck];
  const float4 wv = reinterpret_cast<const float4*>(convw)[cv];
  const float A = ssm_a[h], dtb = dt_bias[h], nw = norm_w[v];
  const float qscale = rsqrtf(128.f);
  const int KP = KV + (KV >> 2), NB8 = (KV >> 8) * 8;      // A8 row stride of oq, record row stride of orr
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float xq = qkv[t * C + cq], xk = qkv[t * C + ck], xv = qkv[t * C + cv];
    float yq = wq.x * hq0 + wq.y * hq1 + wq.z * hq2 + wq.w * xq;
    float yk = wk.x * hk0 + wk.y * hk1 + wk.z * hk2 + wk.w * xk;
    float yv = wv.x * hv0 + wv.y * hv1 + wv.z * hv2 + wv.w * xv;
    hq0 = hq1; hq1 = hq2; hq2 = xq;
    hk0 = hk1; hk1 = hk2; hk2 = xk;
    hv0 = hv1; hv1 = hv2; hv2 = xv;
    yq = silu(yq); yk = silu(yk); yv = silu(yv);
    // L2 norms of q and k over the key head (128)
    float aq = warp_sum(yq * yq), ak = warp_sum(yk * yk);
    if (lane == 0) { red[warp] = aq; red[4 + warp] = ak; }
    __syncthreads();
    const float nq = red[0] + red[1] + red[2] + red[3];
    const float nk = red[4] + red[5] + red[6] + red[7];
    sq[v] = yq * rsqrtf(nq + 1e-6f) * qscale;
    sk[v] = yk * rsqrtf(nk + 1e-6f);
    const float sp = araw[t * NV + h] + dtb;
    const float g = A * (sp > 20.f ? sp : log1pf(__expf(sp)));
    const float decay = __expf(g);
    const float beta = 1.f / (1.f + __expf(-braw[t * NV + h]));
    __syncthreads();
    float kv = 0.f;
#pragma unroll
    for (int k = 0; k < 128; ++k) kv += s[k] * sk[k];
    const float delta = (yv - decay * kv) * beta;
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < 128; ++k) { s[k] = s[k] * decay + sk[k] * delta; o += s[k] * sq[k]; }
    // state + conv history after token t
    const int so = cyc + 1 + t;
    float* Sout = S + ((i64)(so % NSS) * NV + h) * HS;
#pragma unroll
    for (int k = 0; k < 128; ++k) Sout[k * 128 + v] = s[k];
    float* co = conv + (i64)(so % NSC) * 3 * C;
    co[cv] = hv0; co[C + cv] = hv1; co[2 * C + cv] = hv2;
    if (h < NK) {
      co[cq] = hq0; co[C + cq] = hq1; co[2 * C + cq] = hq2;
      co[ck] = hk0; co[C + ck] = hk1; co[2 * C + ck] = hk2;
    }
    // gated RMSNorm over the head, * silu(z)
    const float ao = warp_sum(o * o);
    __syncthreads();
    if (lane == 0) red[warp] = ao;
    __syncthreads();
    const float rms = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    const float val = o * rms * nw * silu(z[t * KV + 128 * h + v]);
    // A8 quant: element e = 128h + v, one warp = one 32-block
    const float amax = warp_max(fabsf(val));
    const float dq = amax / 127.f;
    const int q = amax > 0.f ? (int)roundf(val / dq) : 0;
    const int e = 128 * h + v;
    oq[(i64)t * KP + a8_pos(e)] = (i8)q;
    int si = q;
    si += __shfl_xor_sync(0xffffffffu, si, 1);
    si += __shfl_xor_sync(0xffffffffu, si, 2);
    si += __shfl_xor_sync(0xffffffffu, si, 4);
    si += __shfl_xor_sync(0xffffffffu, si, 8);
    if (lane == 0) sdd[warp] = dq;
    if ((lane & 15) == 0) shs[2 * warp + (lane >> 4)] = dq * (float)si;
    __syncthreads();
    if (v < 4) {   // records (b = h/2, L = 2j+hh) for this head's two 64-chunks
      const int jl = v >> 1, hh = v & 1, j = 2 * (h & 1) + jl;
      orr[(i64)t * NB8 + (h >> 1) * 8 + 2 * j + hh] =
          make_float4(sdd[2 * jl], sdd[2 * jl + 1], shs[4 * jl + hh], shs[4 * jl + 2 + hh]);
    }
  }
}
#define GDN_ENTRY(T) \
extern "C" __global__ void __launch_bounds__(128) gdn_step_t##T(const float* qkv, const float* z, const float* braw, \
    const float* araw, const float* convw, const float* ssm_a, const float* dt_bias, const float* norm_w, float eps, \
    float* S, float* conv, const int* ctl, int NK, int NSS, int NSC, i8* oq, float4* orr) { \
  gdn_body<T>(qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w, eps, S, conv, ctl, NK, NSS, NSC, oq, orr); }
GDN_ENTRY(1)
GDN_ENTRY(2)
GDN_ENTRY(3)
GDN_ENTRY(4)

// ================================================================== gated delta-net prefill (3 passes)
// pre  : grid (n, 2 NK + NV), block 128.  y < NK: q heads, < 2 NK: k heads, else v heads.
//        causal conv (history = 3 raw inputs before the chunk) + SiLU, L2 norm of q/k
//        (q also * 1/sqrt(128)), and per value head the decay / beta gates of token t.
// recur: grid NV (value heads), block 128 (thread = value column); sequential over tokens,
//        state slot ctl[0] % NSS updated in place; writes the raw delta-rule output o.
// post : grid (n, NV), block 128: gated RMSNorm(o) * SiLU(z) -> fp16 for the out-projection.
template <typename IN>
__device__ __forceinline__ float ld_in(const IN* p, i64 i);
template <> __device__ __forceinline__ float ld_in<float>(const float* p, i64 i) { return p[i]; }
template <> __device__ __forceinline__ float ld_in<half>(const half* p, i64 i) { return __half2float(p[i]); }

template <typename IN>
__device__ __forceinline__ void gdn_pre_body(const IN* __restrict__ qkv, const IN* __restrict__ braw,
    const IN* __restrict__ araw, int n, const float* __restrict__ convw, const float* __restrict__ hist,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias, int NK,
    float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vv, float* __restrict__ gates) {
  __shared__ float red[4];
  const int NV = gridDim.y - 2 * NK, C = 256 * NK + 128 * NV;
  const int t = blockIdx.x, grp = blockIdx.y, v = threadIdx.x, lane = v & 31, warp = v >> 5;
  int c;
  if (grp < NK) c = 128 * grp + v;
  else if (grp < 2 * NK) c = 128 * NK + 128 * (grp - NK) + v;
  else c = 256 * NK + 128 * (grp - 2 * NK) + v;
  const float4 w = reinterpret_cast<const float4*>(convw)[c];
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int tt = t - 3 + i;                       // token index of tap i
    x[i] = tt >= 0 ? ld_in<IN>(qkv, (i64)tt * C + c) : hist[(3 + tt) * C + c];
  }
  const float y = silu(w.x * x[0] + w.y * x[1] + w.z * x[2] + w.w * x[3]);
  if (grp >= 2 * NK) {
    const int h = grp - 2 * NK;
    vv[((i64)t * NV + h) * 128 + v] = y;
    if (v == 0) {
      const float sp = ld_in<IN>(araw, (i64)t * NV + h) + dt_bias[h];
      gates[((i64)t * NV + h) * 2] = __expf(ssm_a[h] * (sp > 20.f ? sp : log1pf(__expf(sp))));
      gates[((i64)t * NV + h) * 2 + 1] = 1.f / (1.f + __expf(-ld_in<IN>(braw, (i64)t * NV + h)));
    }
    return;
  }
  const float ss = warp_sum(y * y);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float nrm = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
  if (grp < NK) qn[((i64)t * NK + grp) * 128 + v] = y * nrm * rsqrtf(128.f);
  else kn[((i64)t * NK + grp - NK) * 128 + v] = y * nrm;
}
extern "C" __global__ void __launch_bounds__(128) gdn_pre_f16(const half* qkv, const half* braw, const half* araw,
    int n, const float* convw, const float* hist, const float* ssm_a, const float* dt_bias, int NK,
    float* qn, float* kn, float* vv, float* gates) {
  gdn_pre_body<half>(qkv, braw, araw, n, convw, hist, ssm_a, dt_bias, NK, qn, kn, vv, gates);
}

// recurrence: tokens in tiles of RT; the next tile's q / k / v / gates go to shared memory while
// the current tile is computed (one __syncthreads per tile); the token loop stays rolled so the
// 128-register state update is emitted once (an unrolled tile overflowed the instruction cache).
#define RT 12
extern "C" __global__ void __launch_bounds__(128) gdn_recur2(const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ vv, const float* __restrict__ gates, int n, int NK, int NSS, float* __restrict__ S,
    const int* __restrict__ ctl, float* __restrict__ o) {
  const int NV = gridDim.x, h = blockIdx.x, kh = h % NK, v = threadIdx.x;
  __shared__ __align__(16) float sq[2][RT][128], sk[2][RT][128], sv[2][RT][128];
  __shared__ float2 sg[2][RT];
  float* Sp = S + ((i64)(ctl[0] % NSS) * NV + h) * 16384;
  float s[128];
#pragma unroll
  for (int k = 0; k < 128; ++k) s[k] = Sp[k * 128 + v];
  const int ntile = (n + RT - 1) / RT;
  for (int i = 0; i < RT && i < n; ++i) {
    sq[0][i][v] = qn[((i64)i * NK + kh) * 128 + v];
    sk[0][i][v] = kn[((i64)i * NK + kh) * 128 + v];
    sv[0][i][v] = vv[((i64)i * NV + h) * 128 + v];
  }
  if (v < RT && v < n) sg[0][v] = reinterpret_cast<const float2*>(gates)[(i64)v * NV + h];
  __syncthreads();
  for (int tile = 0; tile < ntile; ++tile) {
    const int b = tile & 1, t0 = tile * RT, t1 = t0 + RT;
    for (int i = 0; i < RT && t1 + i < n; ++i) {
      const int t = t1 + i;
      sq[b ^ 1][i][v] = qn[((i64)t * NK + kh) * 128 + v];
      sk[b ^ 1][i][v] = kn[((i64)t * NK + kh) * 128 + v];
      sv[b ^ 1][i][v] = vv[((i64)t * NV + h) * 128 + v];
    }
    if (v < RT && t1 + v < n) sg[b ^ 1][v] = reinterpret_cast<const float2*>(gates)[(i64)(t1 + v) * NV + h];
    const int cnt = min(RT, n - t0);
#pragma unroll 1
    for (int i = 0; i < cnt; ++i) {
      const float4* k4 = reinterpret_cast<const float4*>(sk[b][i]);
      const float4* q4 = reinterpret_cast<const float4*>(sq[b][i]);
      const float2 gb = sg[b][i];
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float4 kk = k4[j];
        a0 += s[4 * j] * kk.x; a1 += s[4 * j + 1] * kk.y; a2 += s[4 * j + 2] * kk.z; a3 += s[4 * j + 3] * kk.w;
      }
      const float delta = (sv[b][i][v] - gb.x * ((a0 + a1) + (a2 + a3))) * gb.y;
      float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float4 kk = k4[j], qq = q4[j];
        s[4 * j] = s[4 * j] * gb.x + kk.x * delta;         o0 += s[4 * j] * qq.x;
        s[4 * j + 1] = s[4 * j + 1] * gb.x + kk.y * delta; o1 += s[4 * j + 1] * qq.y;
        s[4 * j + 2] = s[4 * j + 2] * gb.x + kk.z * delta; o2 += s[4 * j + 2] * qq.z;
        s[4 * j + 3] = s[4 * j + 3] * gb.x + kk.w * delta; o3 += s[4 * j + 3] * qq.w;
      }
      o[((i64)(t0 + i) * NV + h) * 128 + v] = (o0 + o1) + (o2 + o3);
    }
    __syncthreads();
  }
#pragma unroll
  for (int k = 0; k < 128; ++k) Sp[k * 128 + v] = s[k];
}

extern "C" __global__ void __launch_bounds__(128) gdn_post_f16(const float* __restrict__ o, const half* __restrict__ z,
    const float* __restrict__ norm_w, float eps, half* __restrict__ out) {
  __shared__ float red[4];
  const int NV = gridDim.y, KV = 128 * NV;
  const int t = blockIdx.x, h = blockIdx.y, v = threadIdx.x, lane = v & 31, warp = v >> 5;
  const float x = o[((i64)t * NV + h) * 128 + v];
  const float ss = warp_sum(x * x);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
  const float zz = __half2float(z[(i64)t * KV + 128 * h + v]);
  out[(i64)t * KV + 128 * h + v] = __float2half_rn(x * r * norm_w[v] * silu(zz));
}

// ================================================================== prefill elementwise helpers
// RMSNorm fp32 rows -> fp16 (cuBLAS input); grid n, block 1024
extern "C" __global__ void __launch_bounds__(1024) rms_f16(const float* __restrict__ x, const float* __restrict__ w,
    float eps, int K, half* __restrict__ out) {
  __shared__ float red[32];
  const i64 row = blockIdx.x;
  const float* xr = x + row * K;
  float ss = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / (float)K + eps);
  for (int i = threadIdx.x; i < K; i += blockDim.x) out[row * K + i] = __float2half_rn(xr[i] * r * w[i]);
}
// g = silu(g) * u in fp16 (in place), n elements, vectorized by 2
extern "C" __global__ void silu_mul_f16(half2* __restrict__ g, const half2* __restrict__ u, i64 n2) {
  for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n2; i += (i64)gridDim.x * blockDim.x) {
    const float2 a = __half22float2(g[i]), b = __half22float2(u[i]);
    g[i] = __floats2half2_rn(silu(a.x) * b.x, silu(a.y) * b.y);
  }
}
// ================================================================== attention prep
// grid = (NQ + NKV, T): blockIdx.x < NQ -> q head, else kv head; block = 256 (thread = dim)
// qg [T][NQ * 512]: per q head [q(256) | gate(256)];  kr, vr [T][NKV * 256]
// q_out [T][NQ][256] fp32;  position of token t = ctl[1] + t
// KV cache [ctx][NKV][256]: fp16 (ks == nullptr) or int8 with one fp16 scale per 32 values in
// ks, vs [ctx][NKV][8] (llama.cpp's q8_0 rounding)
extern "C" __global__ void __launch_bounds__(256) attn_prep(const float* __restrict__ qg,
    const float* __restrict__ kr, const float* __restrict__ vr, const float* __restrict__ qnw,
    const float* __restrict__ knw, float eps, float rope_base, int rope_dim, const int* __restrict__ ctl, int NQ,
    float* __restrict__ q_out, void* __restrict__ kc, void* __restrict__ vc, half* __restrict__ ks,
    half* __restrict__ vs) {
  __shared__ float red[8], xs[256];
  const int NKV = gridDim.x - NQ;
  const int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5;
  const int pos = ctl[1] + t;
  const bool isq = head < NQ;
  float x = isq ? qg[(i64)t * NQ * 512 + 512 * head + d] : kr[(i64)t * NKV * 256 + 256 * (head - NQ) + d];
  float ss = warp_sum(x * x);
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
    q_out[((i64)t * NQ + head) * 256 + d] = x;
  } else {
    const int kvh = head - NQ;
    const i64 off = ((i64)pos * NKV + kvh) * 256 + d;
    const float v = vr[(i64)t * NKV * 256 + 256 * kvh + d];
    if (ks == nullptr) {
      reinterpret_cast<half*>(kc)[off] = __float2half_rn(x);
      reinterpret_cast<half*>(vc)[off] = __float2half_rn(v);
    } else {                                     // a warp = one 32-value block
      const half hk = __float2half_rn(warp_max(fabsf(x)) / 127.f), hv = __float2half_rn(warp_max(fabsf(v)) / 127.f);
      const float dk = __half2float(hk), dv = __half2float(hv);
      reinterpret_cast<i8*>(kc)[off] = (i8)(dk > 0.f ? (int)roundf(x / dk) : 0);
      reinterpret_cast<i8*>(vc)[off] = (i8)(dv > 0.f ? (int)roundf(v / dv) : 0);
      if (lane == 0) {
        ks[((i64)pos * NKV + kvh) * 8 + warp] = hk;
        vs[((i64)pos * NKV + kvh) * 8 + warp] = hv;
      }
    }
  }
}

// int8 KV rows [0, L) -> fp16 [L][NKV][256] (prefill attention runs on fp16 K/V)
extern "C" __global__ void kv_dequant_f16(const i8* __restrict__ kc, const half* __restrict__ ks, i64 n,
    half* __restrict__ out) {
  for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x)
    out[i] = __float2half_rn((float)kc[i] * __half2float(ks[i >> 5]));
}
__device__ __forceinline__ uint4 dq8x8(uint2 w, float s) {      // 8 int8 * s -> 8 halves
  uint4 o;
  u32* op = reinterpret_cast<u32*>(&o);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const u32 x = (k < 2 ? w.x : w.y) >> (16 * (k & 1));
    const half2 h = __floats2half2_rn((float)(i8)(x & 0xffu) * s, (float)(i8)((x >> 8) & 0xffu) * s);
    op[k] = *reinterpret_cast<const u32*>(&h);
  }
  return o;
}

// ================================================================== attention decode (split-K)
// grid = (NKV kv heads, nsplit); block = 256.  G q heads per kv head; rows r = G*t + g.
// keys [split*chunk, ...) of [0, ctl[1] + T); token t sees keys <= ctl[1] + t.
// part_m/part_l [NKV][nsplit][4G], part_o [NKV][nsplit][4G][256]
template <int T, int G, bool Q8>
__device__ __forceinline__ void attn_dec_body(const float* __restrict__ q, const void* __restrict__ kc,
    const void* __restrict__ vc, const half* __restrict__ ks, const half* __restrict__ vs,
    const int* __restrict__ ctl, int chunk, float scale,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
  constexpr int R = G * T, RM = 4 * G;
  extern __shared__ __align__(16) float dyn_sq[];          // [R][256], dynamic: large T needs > 48 KB
  float (*sq)[256] = reinterpret_cast<float (*)[256]>(dyn_sq);
  __shared__ half sk[32][264];
  __shared__ half sv[32][256];
  __shared__ float sp[R][32];
  __shared__ float sm[R], sl[R], salpha[R];
  const int kvh = blockIdx.x, NKV = gridDim.x, NQ = G * NKV, split = blockIdx.y, nsplit = gridDim.y;
  const int tid = threadIdx.x;
  const int pos0 = ctl[1];
  const int nkeys = pos0 + T;
  // fixed number of splits; each covers a multiple of 32 keys sized from the live context
  const int per = max(chunk, ((nkeys + nsplit - 1) / nsplit + 31) / 32 * 32);
  const int k0 = split * per;
  const int k1 = min(nkeys, k0 + per);
  const i64 pbase = (i64)kvh * nsplit + split;
  if (k0 >= nkeys) {
    if (tid < R) { part_m[pbase * RM + tid] = -INFINITY; part_l[pbase * RM + tid] = 0.f; }
    return;
  }
  for (int i = tid; i < R * 256; i += 256) {
    const int r = i >> 8, dd = i & 255, t = r / G, g = r - G * t;
    sq[r][dd] = q[((i64)t * NQ + G * kvh + g) * 256 + dd] * scale;
  }
  if (tid < R) { sm[tid] = -INFINITY; sl[tid] = 0.f; }
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  for (int kt = k0; kt < k1; kt += 32) {
    const int nk = min(32, k1 - kt);
    __syncthreads();
    for (int i = tid; i < 32 * 32; i += 256) {     // 32 keys x 32 chunks of 8 halves
      const int j = i >> 5, c = i & 31;
      uint4 kvv = make_uint4(0, 0, 0, 0), vvv = make_uint4(0, 0, 0, 0);
      if (j < nk) {
        const i64 row = (i64)(kt + j) * NKV + kvh, off = row * 256 + 8 * c;
        if (Q8) {
          kvv = dq8x8(*reinterpret_cast<const uint2*>(reinterpret_cast<const i8*>(kc) + off),
                      __half2float(ks[row * 8 + (c >> 2)]));
          vvv = dq8x8(*reinterpret_cast<const uint2*>(reinterpret_cast<const i8*>(vc) + off),
                      __half2float(vs[row * 8 + (c >> 2)]));
        } else {
          kvv = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(kc) + off);
          vvv = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(vc) + off);
        }
      }
      *reinterpret_cast<uint4*>(&sk[j][8 * c]) = kvv;
      *reinterpret_cast<uint4*>(&sv[j][8 * c]) = vvv;
    }
    __syncthreads();
    // scores: (r, j) pairs, 4 threads per pair; thread `part` takes half2 words 4*dd + part,
    // so a warp's 8 keys x 4 parts hit 32 different banks (row stride 132 words)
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
      if (part == 0) {
        const int t = r / G;
        const bool ok = j < nk && (kt + j) <= pos0 + t;
        sp[r][j] = ok ? sacc : -INFINITY;
      }
    }
    __syncthreads();
    // online softmax per row (one warp per row, lane = key)
    const int warp = tid >> 5, lane = tid & 31;
    for (int r = warp; r < R; r += 8) {
      const float sc = sp[r][lane];
      const float mt = warp_max(sc);
      const float mold = sm[r];
      const float mnew = fmaxf(mold, mt);
      const float p = mnew == -INFINITY ? 0.f : __expf(sc - mnew);
      const float ps = warp_sum(p);
      sp[r][lane] = p;
      if (lane == 0) {
        const float a = mold == -INFINITY ? 0.f : __expf(mold - mnew);
        salpha[r] = a;
        sl[r] = sl[r] * a + ps;
        sm[r] = mnew;
      }
    }
    __syncthreads();
    // P V: thread = output dim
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
  for (int r = 0; r < R; ++r) part_o[(pbase * RM + r) * 256 + tid] = acc[r];
  if (tid < R) { part_m[pbase * RM + tid] = sm[tid]; part_l[pbase * RM + tid] = sl[tid]; }
}
#define ATT_ENTRY(T, G) \
extern "C" __global__ void __launch_bounds__(256) attn_decode_t##T##_g##G(const float* q, const void* kc, \
    const void* vc, const half* ks, const half* vs, const int* ctl, int chunk, float scale, float* pm, float* pl, \
    float* po) { attn_dec_body<T, G, false>(q, kc, vc, ks, vs, ctl, chunk, scale, pm, pl, po); } \
extern "C" __global__ void __launch_bounds__(256) attn_decode_t##T##_g##G##_q8(const float* q, const void* kc, \
    const void* vc, const half* ks, const half* vs, const int* ctl, int chunk, float scale, float* pm, float* pl, \
    float* po) { attn_dec_body<T, G, true>(q, kc, vc, ks, vs, ctl, chunk, scale, pm, pl, po); }
#define ATT_ENTRIES(G) ATT_ENTRY(1, G) ATT_ENTRY(2, G) ATT_ENTRY(3, G) ATT_ENTRY(4, G)
ATT_ENTRIES(4)
ATT_ENTRIES(6)

// ================================================================== attention combine + gate + A8
// grid = (NQ q heads, T); block = 256 (thread = dim).  Output head qh = super-block qh of K = 256 NQ.
extern "C" __global__ void __launch_bounds__(256) attn_combine(const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ part_o, int nsplit, int G,
    const float* __restrict__ qg, i8* __restrict__ oq, float4* __restrict__ orr) {
  __shared__ float sdd[8], shs[16];
  const int NQ = gridDim.x, RM = 4 * G;
  const int qh = blockIdx.x, t = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5;
  const int kvh = qh / G, r = G * t + (qh - G * kvh);
  float m = -INFINITY;
  for (int s = 0; s < nsplit; ++s) m = fmaxf(m, part_m[((i64)kvh * nsplit + s) * RM + r]);
  float l = 0.f, o = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    const i64 pb = ((i64)kvh * nsplit + s) * RM + r;
    const float ms = part_m[pb];
    if (ms == -INFINITY) continue;
    const float w = __expf(ms - m);
    l += part_l[pb] * w;
    o += part_o[pb * 256 + d] * w;
  }
  o = o / l;
  const float gate = qg[(i64)t * NQ * 512 + 512 * qh + 256 + d];
  const float val = o / (1.f + __expf(-gate));
  const float amax = warp_max(fabsf(val));
  const float dq = amax / 127.f;
  const int q = amax > 0.f ? (int)roundf(val / dq) : 0;
  oq[(i64)t * NQ * 320 + a8_pos(256 * qh + d)] = (i8)q;     // A8 row stride K + K/4, K = 256 NQ
  int si = q;
  si += __shfl_xor_sync(0xffffffffu, si, 1);
  si += __shfl_xor_sync(0xffffffffu, si, 2);
  si += __shfl_xor_sync(0xffffffffu, si, 4);
  si += __shfl_xor_sync(0xffffffffu, si, 8);
  if (lane == 0) sdd[warp] = dq;
  if ((lane & 15) == 0) shs[2 * warp + (lane >> 4)] = dq * (float)si;
  __syncthreads();
  if (d < 8) {
    const int j = d >> 1, hh = d & 1;
    orr[(i64)t * NQ * 8 + qh * 8 + d] = make_float4(sdd[2 * j], sdd[2 * j + 1], shs[4 * j + hh], shs[4 * j + 2 + hh]);
  }
}

// ================================================================== sampling (llama.cpp order)
// top_k -> top_p -> min_p -> temperature, greedy when temperature <= 0.
// Exact top-64 per row: logits become 64-bit keys (orderable float bits << 32 | ~index, so ties
// prefer the lower token id); stage 1 bitonic-sorts each 2048-wide chunk in shared memory and keeps
// 64 keys, stage 2 sorts the nblk*64 survivors of a row and runs the sampler chain.
#define TOPK_MAX 64
typedef unsigned long long u64;
__device__ __forceinline__ u64 fkey(float v, unsigned idx) {
  const unsigned u = __float_as_uint(v);
  const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((u64)o << 32) | (u64)(0xFFFFFFFFu - idx);
}
__device__ __forceinline__ float kval(u64 key) {
  const unsigned o = (unsigned)(key >> 32);
  return __uint_as_float((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}
__device__ __forceinline__ int kidx(u64 key) { return (int)(0xFFFFFFFFu - (unsigned)(key & 0xFFFFFFFFull)); }
__device__ __forceinline__ void bitonic_desc(u64* s, int n) {
  for (int k = 2; k <= n; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const u64 a = s[i], b = s[ixj];
          const bool desc = (i & k) == 0;
          if ((a < b) == desc) { s[i] = b; s[ixj] = a; }
        }
      }
      __syncthreads();
    }
}
// grid (nblk, T), block 256; chunk = ceil(V / nblk) <= 2048
extern "C" __global__ void __launch_bounds__(256) topk_stage1(const float* __restrict__ logits, int V, i64 ldl,
    int k, u64* __restrict__ cand) {
  __shared__ u64 s[2048];
  const int b = blockIdx.x, t = blockIdx.y, nblk = gridDim.x;
  const int chunk = (V + nblk - 1) / nblk;
  const int c0 = b * chunk;
  const float* lr = logits + (i64)t * ldl;
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
    const int g = c0 + i;
    s[i] = (i < chunk && g < V) ? fkey(lr[g], (unsigned)g) : 0ull;
  }
  __syncthreads();
  bitonic_desc(s, 2048);
  for (int r = threadIdx.x; r < k; r += blockDim.x) cand[((i64)t * nblk + b) * k + r] = s[r];
}
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// grid T, block 1024, dynamic smem = next_pow2(nblk * k) * 8 bytes
// params: [temperature, top_p, min_p, seed_lo, seed_hi] (seeds bit-cast), iparams: [top_k]
// out_ids[t] = sampled token; out_prob/out_tok [T][TOPK_MAX]: final distribution over the candidates
extern "C" __global__ void __launch_bounds__(1024) topk_stage2(const u64* __restrict__ cand, int n, int npow2,
    const float* __restrict__ params, const int* __restrict__ iparams, int* __restrict__ ctl,
    i64* __restrict__ out_ids, float* __restrict__ out_prob, int* __restrict__ out_tok) {
  extern __shared__ u64 sk[];
  __shared__ float topv[TOPK_MAX], prob[TOPK_MAX];
  __shared__ int topi[TOPK_MAX];
  const int t = blockIdx.x;
  for (int i = threadIdx.x; i < npow2; i += blockDim.x) sk[i] = i < n ? cand[(i64)t * n + i] : 0ull;
  __syncthreads();
  bitonic_desc(sk, npow2);
  const int kk = min(TOPK_MAX, max(1, iparams[0] > 0 ? iparams[0] : TOPK_MAX));
  if (threadIdx.x < kk) { topv[threadIdx.x] = kval(sk[threadIdx.x]); topi[threadIdx.x] = kidx(sk[threadIdx.x]); }
  __syncthreads();
  if (threadIdx.x == 0) {
    const float temp = params[0], top_p = params[1], min_p = params[2];
    int keep = kk;
    float z = 0.f;
    for (int i = 0; i < keep; ++i) { prob[i] = __expf(topv[i] - topv[0]); z += prob[i]; }
    if (top_p < 1.f) {      // top_p on the temperature-1 distribution of the top-k
      float cum = 0.f;
      for (int i = 0; i < keep; ++i) { cum += prob[i] / z; if (cum >= top_p) { keep = i + 1; break; } }
    }
    if (min_p > 0.f) {      // min_p relative to the most likely candidate
      int m = 1;
      while (m < keep && prob[m] >= min_p * prob[0]) ++m;
      keep = m;
    }
    int pick = 0;
    if (temp > 0.f) {
      float zz = 0.f;
      for (int i = 0; i < keep; ++i) { prob[i] = __expf((topv[i] - topv[0]) / temp); zz += prob[i]; }
      for (int i = 0; i < keep; ++i) prob[i] /= zz;
      const unsigned long long seed = ((unsigned long long)__float_as_uint(params[4]) << 32) | __float_as_uint(params[3]);
      const unsigned long long ctr = (unsigned long long)(unsigned)ctl[2];
      const float u = (float)(splitmix64(seed ^ (ctr * 0xD1B54A32D192ED03ull) ^ (unsigned long long)t) >> 40)
                      * (1.f / 16777216.f);
      float acc = 0.f;
      pick = keep - 1;
      for (int i = 0; i < keep; ++i) { acc += prob[i]; if (u < acc) { pick = i; break; } }
    } else {
      for (int i = 0; i < keep; ++i) prob[i] = i == 0 ? 1.f : 0.f;
    }
    for (int i = keep; i < TOPK_MAX; ++i) prob[i] = 0.f;
    out_ids[t] = (i64)topi[pick];
  }
  __syncthreads();
  if (threadIdx.x == 0 && t == gridDim.x - 1) ctl[2] += 1;
  if (out_prob != nullptr && threadIdx.x < TOPK_MAX) {
    out_prob[t * TOPK_MAX + threadIdx.x] = threadIdx.x < kk ? prob[threadIdx.x] : 0.f;
    out_tok[t * TOPK_MAX + threadIdx.x] = threadIdx.x < kk ? topi[threadIdx.x] : -1;
  }
}

// advance the device-side counters after a plain (non-speculative) step of T tokens
extern "C" __global__ void advance_ctl(int* ctl, int T, int cyc) {
  ctl[0] = (ctl[0] + T) % cyc;
  ctl[1] += T;
}

__device__ __forceinline__ void block_argmax(float& v, int& i, float* rv, int* ri) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
  }
  __syncthreads();
  if (lane == 0) { rv[warp] = v; ri[warp] = i; }
  __syncthreads();
  v = lane < nw ? rv[lane] : -INFINITY;
  i = lane < nw ? ri[lane] : 0x7fffffff;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
  }
}
// ================================================================== MTP speculative step helpers
// After a T=2 main step on ids = [pending x_P, draft d_{P+1}] and sampling samp = [y_{P+1}, y_{P+2}]
// from logits rows 0/1: the draft is deterministic, so "accept iff y_{P+1} == d" is exactly the
// speculative-sampling rule.  Writes the MTP rows' tokens, the next pending token, advances ctl
// (delta-net slot counter and position) and records the step's output tokens.
extern "C" __global__ void mtp_verify(i64* __restrict__ ids, const i64* __restrict__ samp, i64* __restrict__ mtp_ids,
    int* __restrict__ ctl, int* __restrict__ ctl_m, int cyc, i64* __restrict__ step_out, int* __restrict__ acc_flag,
    i64* __restrict__ out_log, int log_cap) {
  const i64 d = ids[1], y0 = samp[0], y1 = samp[1];
  const int acc = (y0 == d) ? 1 : 0;
  const int P = ctl[1];
  mtp_ids[0] = y0;
  mtp_ids[1] = y1;
  ctl_m[1] = P;
  ids[0] = acc ? y1 : y0;
  ctl[0] = (ctl[0] + 1 + acc) % cyc;
  ctl[1] = P + 1 + acc;
  step_out[0] = 1 + acc;
  step_out[1] = y0;
  step_out[2] = y1;
  *acc_flag = acc;
  const int c = min(ctl[3], log_cap - 2);       // the log is informational; never write past it
  out_log[c] = y0;
  if (acc) out_log[c + 1] = y1;
  ctl[3] = c + 1 + acc;
}

// MTP input rows: cat[t] = [rms(e_t) * enorm | rms(rms(x_t) * onorm) * hnorm], grid (2, T), block 1024,
// D = hidden size (a multiple of 1024, at most 8192)
extern "C" __global__ void __launch_bounds__(1024) mtp_concat(const float* __restrict__ e, const float* __restrict__ x,
    const float* __restrict__ enorm, const float* __restrict__ onorm, const float* __restrict__ hnorm, float eps, int D,
    float* __restrict__ cat) {
  __shared__ float red[32];
  const int half = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, per = D >> 10;
  float v[8];
  const float* src = (half == 0 ? e : x) + (i64)t * D;
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = k < per ? src[tid + 1024 * k] : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
  ss = block_sum(ss, red);
  float r = rsqrtf(ss / (float)D + eps);
  if (half == 1) {
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < per ? v[k] * r * onorm[tid + 1024 * k] : 0.f;
    float s2 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s2 += v[k] * v[k];
    s2 = block_sum(s2, red);
    r = rsqrtf(s2 / (float)D + eps);
  }
  const float* w = half == 0 ? enorm : hnorm;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (k < per) cat[(i64)t * 2 * D + half * D + tid + 1024 * k] = v[k] * r * w[tid + 1024 * k];
}

// greedy draft = argmax of MTP logits row acc_flag (1 after an accepted draft, else 0) -> ids[1]
extern "C" __global__ void __launch_bounds__(256) argmax_stage1(const float* __restrict__ logits, int V, i64 ldl,
    float* __restrict__ bv, int* __restrict__ bi) {
  __shared__ float rv[8];
  __shared__ int ri[8];
  const int b = blockIdx.x, t = blockIdx.y, nblk = gridDim.x;
  const int chunk = (V + nblk - 1) / nblk;
  const int c0 = b * chunk, c1 = min(V, c0 + chunk);
  const float* lr = logits + (i64)t * ldl;
  float v = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x)
    if (lr[i] > v) { v = lr[i]; idx = i; }
  block_argmax(v, idx, rv, ri);
  if (threadIdx.x == 0) { bv[t * nblk + b] = v; bi[t * nblk + b] = idx; }
}
extern "C" __global__ void __launch_bounds__(256) argmax_select(const float* __restrict__ bv, const int* __restrict__ bi,
    int nblk, const int* __restrict__ acc_flag, i64* __restrict__ ids, const int* __restrict__ id_map) {
  __shared__ float rv[8];
  __shared__ int ri[8];
  const int row = acc_flag ? *acc_flag : 0;
  float v = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = threadIdx.x; i < nblk; i += blockDim.x) {
    const float c = bv[row * nblk + i];
    const int ci = bi[row * nblk + i];
    if (c > v || (c == v && ci < idx)) { v = c; idx = ci; }
  }
  block_argmax(v, idx, rv, ri);
  if (threadIdx.x == 0) ids[1] = (i64)(id_map ? id_map[idx] : idx);    // reduced draft vocab -> token id
}

// plain decode: append the sampled token to the output log
extern "C" __global__ void log_token(const i64* __restrict__ ids, int* __restrict__ ctl, i64* __restrict__ out_log,
    int log_cap) {
  const int c = min(ctl[3], log_cap - 1);
  out_log[c] = ids[0];
  ctl[3] = c + 1;
}
"""

K.register_source(SRC)

HEAD_DIM_V = 128          # delta-net head size (key and value)
HEAD_DIM_ATT = 256        # full-attention head size
ATT_GROUPS = (4, 6)       # GQA group sizes with compiled attention kernels


@dataclass(frozen=True)
class GdnShape:
    """Delta-net head counts: ``nk`` key heads (q/k), ``nv`` value heads (``nv % nk == 0``)."""
    nk: int = 16
    nv: int = 32

    @property
    def conv_dim(self) -> int:
        return (2 * self.nk + self.nv) * HEAD_DIM_V

    @property
    def value_dim(self) -> int:
        return self.nv * HEAD_DIM_V


@dataclass(frozen=True)
class AttnShape:
    """Full-attention head counts: ``nq`` query heads sharing ``nkv`` K/V heads."""
    nq: int = 16
    nkv: int = 4

    @property
    def group(self) -> int:
        return self.nq // self.nkv


@dataclass(frozen=True)
class Slots:
    """Recurrent-state slot counts (delta-net state ``nss``, conv history ``nsc``)."""
    nss: int = 2
    nsc: int = 3

    @property
    def cycle(self) -> int:
        return self.nss * self.nsc // math.gcd(self.nss, self.nsc)


GDN_9B = GdnShape()
ATTN_9B = AttnShape()
SLOTS = Slots()


def gdn_step(T: int, qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w, eps, S, conv, ctl, act: K.Act8,
             shape: GdnShape = GDN_9B, slots: Slots = SLOTS):
    if act.K != shape.value_dim:
        raise ValueError(f"gdn_step writes a K={shape.value_dim} A8 activation")
    K.launch(f"gdn_step_t{T}", shape.nv, 128,
             (K.ptr(qkv), K.ptr(z), K.ptr(braw), K.ptr(araw), K.ptr(convw), K.ptr(ssm_a), K.ptr(dt_bias),
              K.ptr(norm_w), np.float32(eps), K.ptr(S), K.ptr(conv), K.ptr(ctl), np.int32(shape.nk),
              np.int32(slots.nss), np.int32(slots.nsc), K.ptr(act.q), K.ptr(act.r)))


@dataclass
class KVCache:
    """K/V of one attention layer: ``k``, ``v`` [ctx, nkv, 256] fp16, or int8 with fp16 scales
    ``ks``, ``vs`` [ctx, nkv, 8] (one per 32 values)."""
    k: torch.Tensor
    v: torch.Tensor
    ks: torch.Tensor | None = None
    vs: torch.Tensor | None = None

    @classmethod
    def alloc(cls, rows: int, nkv: int, q8: bool, device) -> "KVCache":
        if not q8:
            return cls(*(torch.zeros(rows, nkv, HEAD_DIM_ATT, dtype=torch.float16, device=device) for _ in range(2)))
        k, v = (torch.zeros(rows, nkv, HEAD_DIM_ATT, dtype=torch.int8, device=device) for _ in range(2))
        ks, vs = (torch.zeros(rows, nkv, HEAD_DIM_ATT // 32, dtype=torch.float16, device=device) for _ in range(2))
        return cls(k, v, ks, vs)

    @property
    def q8(self) -> bool:
        return self.ks is not None

    @staticmethod
    def bytes_per_row(nkv: int, q8: bool) -> int:
        return 2 * nkv * (HEAD_DIM_ATT + HEAD_DIM_ATT // 32 * 2 if q8 else HEAD_DIM_ATT * 2)

    def fp16(self, L: int) -> tuple[torch.Tensor, torch.Tensor]:
        """K, V rows [0, L) as fp16 (a dequantized copy for the int8 cache)."""
        if not self.q8:
            return self.k[:L], self.v[:L]
        out = []
        for t, s in ((self.k, self.ks), (self.v, self.vs)):
            o = torch.empty(L, *t.shape[1:], dtype=torch.float16, device=t.device)
            n = o.numel()
            K.launch("kv_dequant_f16", min(4096, (n + 255) // 256), 256, (K.ptr(t), K.ptr(s), np.int64(n), K.ptr(o)))
            out.append(o)
        return out[0], out[1]


def attn_prep(T: int, qg, kr, vr, qnw, knw, eps, rope_base, rope_dim, ctl, q_out, kv: KVCache,
              shape: AttnShape = ATTN_9B):
    K.launch("attn_prep", (shape.nq + shape.nkv, T), 256,
             (K.ptr(qg), K.ptr(kr), K.ptr(vr), K.ptr(qnw), K.ptr(knw), np.float32(eps), np.float32(rope_base),
              np.int32(rope_dim), K.ptr(ctl), np.int32(shape.nq), K.ptr(q_out), K.ptr(kv.k), K.ptr(kv.v),
              K.ptr(kv.ks), K.ptr(kv.vs)))


def attn_decode(T: int, q, kv: KVCache, ctl, chunk: int, nsplit: int, head_dim: int, pm, pl, po,
                shape: AttnShape = ATTN_9B):
    G = shape.group
    if G not in ATT_GROUPS:
        raise NotImplementedError(f"no attention kernel for GQA group {G}")
    K.launch(f"attn_decode_t{T}_g{G}" + ("_q8" if kv.q8 else ""), (shape.nkv, nsplit), 256,
             (K.ptr(q), K.ptr(kv.k), K.ptr(kv.v), K.ptr(kv.ks), K.ptr(kv.vs), K.ptr(ctl), np.int32(chunk),
              np.float32(1.0 / math.sqrt(head_dim)), K.ptr(pm), K.ptr(pl), K.ptr(po)), shared_mem=G * T * 256 * 4)


def attn_combine(T: int, pm, pl, po, nsplit: int, qg, act: K.Act8, shape: AttnShape = ATTN_9B):
    if act.K != shape.nq * HEAD_DIM_ATT:
        raise ValueError(f"attn_combine writes a K={shape.nq * HEAD_DIM_ATT} A8 activation")
    K.launch("attn_combine", (shape.nq, T), 256,
             (K.ptr(pm), K.ptr(pl), K.ptr(po), np.int32(nsplit), np.int32(shape.group), K.ptr(qg), K.ptr(act.q),
              K.ptr(act.r)))


def attn_workspace(nsplit: int, device, shape: AttnShape = ATTN_9B) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = shape.nkv * nsplit * 4 * shape.group
    pm = torch.empty(rows, dtype=torch.float32, device=device)
    pl = torch.empty(rows, dtype=torch.float32, device=device)
    po = torch.empty(rows * 256, dtype=torch.float32, device=device)
    return pm, pl, po


TOPK_MAX = 64


class Sampler:
    """Device-side top-k / top-p / min-p / temperature sampler (llama.cpp order), graph-capturable.
    Exact top-64 by bitonic sorting (logit, id) keys: 2048-wide chunks, then the survivors."""

    def __init__(self, vocab: int, T: int, device, nblk: int | None = None, k: int = TOPK_MAX):
        self.vocab, self.T, self.k = vocab, T, k
        self.nblk = nblk or -(-vocab // 2048)
        if -(-vocab // self.nblk) > 2048:
            raise ValueError("sampler chunk must be <= 2048")
        self.n = self.nblk * k
        self.npow2 = 1 << (self.n - 1).bit_length()
        self.cand = torch.empty(T * self.n, dtype=torch.int64, device=device)
        self.params = torch.zeros(5, dtype=torch.float32, device=device)
        self.iparams = torch.zeros(1, dtype=torch.int32, device=device)
        self.prob = torch.zeros(T, TOPK_MAX, dtype=torch.float32, device=device)
        self.tok = torch.zeros(T, TOPK_MAX, dtype=torch.int32, device=device)

    def set(self, temperature: float, top_k: int, top_p: float, min_p: float, seed: int) -> None:
        seed &= (1 << 64) - 1
        vals = np.array([temperature, top_p, min_p], dtype=np.float32)
        seeds = np.array([seed & 0xFFFFFFFF, seed >> 32], dtype=np.uint32).view(np.float32)
        self.params.copy_(torch.from_numpy(np.concatenate([vals, seeds])))
        self.iparams.fill_(int(top_k) if top_k and 0 < top_k <= self.k else self.k)

    def __call__(self, logits: torch.Tensor, T: int, ctl: torch.Tensor, out_ids: torch.Tensor) -> None:
        K.launch("topk_stage1", (self.nblk, T), 256,
                 (K.ptr(logits), np.int32(self.vocab), np.int64(logits.stride(0)), np.int32(self.k), K.ptr(self.cand)))
        K.launch("topk_stage2", T, 1024,
                 (K.ptr(self.cand), np.int32(self.n), np.int32(self.npow2), K.ptr(self.params), K.ptr(self.iparams),
                  K.ptr(ctl), K.ptr(out_ids), K.ptr(self.prob), K.ptr(self.tok)), shared_mem=self.npow2 * 8)


def advance_ctl(ctl: torch.Tensor, T: int, slots: Slots = SLOTS) -> None:
    K.launch("advance_ctl", 1, 1, (K.ptr(ctl), np.int32(T), np.int32(slots.cycle)))


def mtp_verify(ids, samp, mtp_ids, ctl, ctl_m, step_out, acc_flag, out_log, slots: Slots = SLOTS) -> None:
    K.launch("mtp_verify", 1, 1, (K.ptr(ids), K.ptr(samp), K.ptr(mtp_ids), K.ptr(ctl), K.ptr(ctl_m),
                                  np.int32(slots.cycle), K.ptr(step_out), K.ptr(acc_flag), K.ptr(out_log),
                                  np.int32(out_log.numel())))


def mtp_concat(T: int, e, x, enorm, onorm, hnorm, eps: float, cat) -> None:
    D = e.shape[-1]
    if D % 1024 or D > 8192 or cat.shape[-1] != 2 * D:
        raise ValueError("mtp_concat needs a hidden size that is a multiple of 1024 (<= 8192)")
    K.launch("mtp_concat", (2, T), 1024, (K.ptr(e), K.ptr(x), K.ptr(enorm), K.ptr(onorm), K.ptr(hnorm),
                                          np.float32(eps), np.int32(D), K.ptr(cat)))


class ArgmaxDraft:
    """Greedy draft token from MTP logits, row chosen on device by the acceptance flag;
    ``id_map`` translates rows of a reduced draft vocabulary back to token ids."""

    def __init__(self, vocab: int, T: int, device, nblk: int = 128, id_map: torch.Tensor | None = None):
        self.vocab, self.nblk, self.id_map = vocab, nblk, id_map
        self.bv = torch.empty(T * nblk, dtype=torch.float32, device=device)
        self.bi = torch.empty(T * nblk, dtype=torch.int32, device=device)

    def __call__(self, logits: torch.Tensor, T: int, acc_flag, ids: torch.Tensor) -> None:
        K.launch("argmax_stage1", (self.nblk, T), 256, (K.ptr(logits), np.int32(self.vocab),
                                                       np.int64(logits.stride(0)), K.ptr(self.bv), K.ptr(self.bi)))
        K.launch("argmax_select", 1, 256, (K.ptr(self.bv), K.ptr(self.bi), np.int32(self.nblk), K.ptr(acc_flag),
                                          K.ptr(ids), K.ptr(self.id_map)))


def log_token(ids, ctl, out_log) -> None:
    K.launch("log_token", 1, 1, (K.ptr(ids), K.ptr(ctl), K.ptr(out_log), np.int32(out_log.numel())))


def gdn_prefill3(n: int, qkv, z, braw, araw, convw, hist, ssm_a, dt_bias, norm_w, eps, S, ctl, out, ws,
                 shape: GdnShape = GDN_9B, slots: Slots = SLOTS) -> None:
    """Three-pass delta-net prefill on fp16 projections (qkv [n, conv_dim], z [n, value_dim], b/a [n, nv]).
    ``hist`` = conv history of the slot (read only); ``ws`` = dict of fp32 scratch buffers."""
    K.launch("gdn_pre_f16", (n, 2 * shape.nk + shape.nv), 128,
             (K.ptr(qkv), K.ptr(braw), K.ptr(araw), np.int32(n), K.ptr(convw), K.ptr(hist), K.ptr(ssm_a),
              K.ptr(dt_bias), np.int32(shape.nk), K.ptr(ws["qn"]), K.ptr(ws["kn"]), K.ptr(ws["vv"]),
              K.ptr(ws["gates"])))
    K.launch("gdn_recur2", shape.nv, 128, (K.ptr(ws["qn"]), K.ptr(ws["kn"]), K.ptr(ws["vv"]), K.ptr(ws["gates"]),
                                          np.int32(n), np.int32(shape.nk), np.int32(slots.nss), K.ptr(S), K.ptr(ctl),
                                          K.ptr(ws["o"])))
    K.launch("gdn_post_f16", (n, shape.nv), 128, (K.ptr(ws["o"]), K.ptr(z), K.ptr(norm_w), np.float32(eps),
                                                 K.ptr(out)))


def gdn_workspace(n: int, device, shape: GdnShape = GDN_9B) -> dict:
    f = dict(dtype=torch.float32, device=device)
    return {"qn": torch.empty(n, shape.nk, 128, **f), "kn": torch.empty(n, shape.nk, 128, **f),
            "vv": torch.empty(n, shape.nv, 128, **f), "gates": torch.empty(n, shape.nv, 2, **f),
            "o": torch.empty(n, shape.nv, 128, **f)}


def rms_f16(x: torch.Tensor, w: torch.Tensor, eps: float, out: torch.Tensor) -> torch.Tensor:
    n, k = x.shape
    K.launch("rms_f16", n, 1024, (K.ptr(x), K.ptr(w), np.float32(eps), np.int32(k), K.ptr(out)))
    return out


def silu_mul_f16(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    n2 = g.numel() // 2
    K.launch("silu_mul_f16", min(4096, (n2 + 255) // 256), 256, (K.ptr(g), K.ptr(u), np.int64(n2)))
    return g
