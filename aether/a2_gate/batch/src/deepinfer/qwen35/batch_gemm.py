"""Batched quantized GEMM for the fast Qwen3.5 path: many tokens against one GGUF matrix (W4A16, tensor cores).

The decode GEMV (``kernels.gemv_t*``) reads a weight matrix once per step and does the dot products on
``dp4a`` for up to 4 tokens: right for one sequence, where a step is bound by the 5.9 GiB weight read.
Decoding B sequences at once reads the weights once for all of them, so the step becomes bound by
arithmetic: 7.9e9 weights x B tokens multiply-adds.  On an A2 at 1 GHz that is
~10 ms per token at the CUDA cores' dp4a rate but ~1.5 ms on the fp16 tensor cores (5.1e12 MAC/s).

These kernels read the fast path's own re-laid-out weights (Q4R / Q6R, see ``kernels.py``) - no second
copy - dequantize each 256-weight super-block to fp16 once per program (fp32 arithmetic, one rounding:
the same fp16 weights the prefill path's ``deq_*_f16`` produces), and multiply them with fp16
activations of up to ``BLOCK_T`` tokens on the tensor cores, accumulating in fp32.

Each weight byte holds two weights 32 apart (Q4R: 64j + e and 64j + 32 + e; Q6R: in lane order), so a
super-block is two K = 128 dots: weights in byte order against activations gathered in the same order.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import kernels as K


@triton.jit
def _q4r_gemm(qs_ptr, sm_ptr, dm_ptr, x_ptr, out_ptr, N, nb, T, ldx, ldo,
              BLOCK_N: tl.constexpr, BLOCK_T: tl.constexpr, ACCUMULATE: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < N
    toks = tl.arange(0, BLOCK_T)
    tok_ok = toks < T
    p = tl.arange(0, 128)
    j = p // 32
    e = p % 32
    k_lo = 64 * j + e                                   # weight index of byte p's low nibble
    k_hi = k_lo + 32
    acc = tl.zeros([BLOCK_N, BLOCK_T], dtype=tl.float32)
    for b in range(0, nb):
        base = (b * N + rows).to(tl.int64)
        q = tl.load(qs_ptr + base[:, None] * 128 + p[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        smb = sm_ptr + base[:, None] * 16 + 4 * j[None, :]
        sc_lo = tl.load(smb, mask=row_ok[:, None], other=0).to(tl.float32)
        sc_hi = tl.load(smb + 1, mask=row_ok[:, None], other=0).to(tl.float32)
        m_lo = tl.load(smb + 2, mask=row_ok[:, None], other=0).to(tl.float32)
        m_hi = tl.load(smb + 3, mask=row_ok[:, None], other=0).to(tl.float32)
        d = tl.load(dm_ptr + base * 2, mask=row_ok, other=0).to(tl.float32)
        dmin = tl.load(dm_ptr + base * 2 + 1, mask=row_ok, other=0).to(tl.float32)
        w_lo = ((d[:, None] * sc_lo) * (q & 15).to(tl.float32) - dmin[:, None] * m_lo).to(tl.float16)
        w_hi = ((d[:, None] * sc_hi) * (q >> 4).to(tl.float32) - dmin[:, None] * m_hi).to(tl.float16)
        xb = x_ptr + toks[:, None] * ldx + 256 * b
        x_lo = tl.load(xb + k_lo[None, :], mask=tok_ok[:, None], other=0.0)
        x_hi = tl.load(xb + k_hi[None, :], mask=tok_ok[:, None], other=0.0)
        acc += tl.dot(w_lo, tl.trans(x_lo))
        acc += tl.dot(w_hi, tl.trans(x_hi))
    o = out_ptr + toks[None, :] * ldo + rows[:, None]
    mask = row_ok[:, None] & tok_ok[None, :]
    if ACCUMULATE:
        acc += tl.load(o, mask=mask, other=0.0)
    tl.store(o, acc, mask=mask)


@triton.jit
def _q6r_gemm(ql_ptr, qh_ptr, sc_ptr, d_ptr, x_ptr, out_ptr, N, nb, T, ldx, ldo,
              BLOCK_N: tl.constexpr, BLOCK_T: tl.constexpr, ACCUMULATE: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < N
    toks = tl.arange(0, BLOCK_T)
    tok_ok = toks < T
    p = tl.arange(0, 128)
    L = p // 16
    k = p % 16
    k_lo = 64 * (L // 2) + 16 * (L % 2) + k             # Q6R lane L = 2j + h, element k
    k_hi = k_lo + 32
    qh_idx = 8 * L + 4 * (k // 8) + (k % 4)
    sh = 2 * ((k // 4) % 2)
    acc = tl.zeros([BLOCK_N, BLOCK_T], dtype=tl.float32)
    for b in range(0, nb):
        base = (b * N + rows).to(tl.int64)
        ql = tl.load(ql_ptr + base[:, None] * 128 + p[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        qh = tl.load(qh_ptr + base[:, None] * 64 + qh_idx[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        s_lo = tl.load(sc_ptr + base[:, None] * 16 + 2 * L[None, :], mask=row_ok[:, None], other=0).to(tl.float32)
        s_hi = tl.load(sc_ptr + base[:, None] * 16 + 2 * L[None, :] + 1, mask=row_ok[:, None], other=0).to(tl.float32)
        d = tl.load(d_ptr + base, mask=row_ok, other=0).to(tl.float32)
        q_lo = (ql & 15) | (((qh >> sh[None, :]) & 3) << 4)
        q_hi = (ql >> 4) | (((qh >> (sh[None, :] + 4)) & 3) << 4)
        w_lo = ((d[:, None] * s_lo) * (q_lo - 32).to(tl.float32)).to(tl.float16)
        w_hi = ((d[:, None] * s_hi) * (q_hi - 32).to(tl.float32)).to(tl.float16)
        xb = x_ptr + toks[:, None] * ldx + 256 * b
        x_lo = tl.load(xb + k_lo[None, :], mask=tok_ok[:, None], other=0.0)
        x_hi = tl.load(xb + k_hi[None, :], mask=tok_ok[:, None], other=0.0)
        acc += tl.dot(w_lo, tl.trans(x_lo))
        acc += tl.dot(w_hi, tl.trans(x_hi))
    o = out_ptr + toks[None, :] * ldo + rows[:, None]
    mask = row_ok[:, None] & tok_ok[None, :]
    if ACCUMULATE:
        acc += tl.load(o, mask=mask, other=0.0)
    tl.store(o, acc, mask=mask)


def gemm(qt: K.QTensor, x: torch.Tensor, out: torch.Tensor, *, n_tokens: int | None = None,
         accumulate: bool = False, block_n: int = 128, block_t: int | None = None,
         num_warps: int = 4, num_stages: int | None = None) -> torch.Tensor:
    """``out[t, :qt.rows] (+)= W @ x[t]`` for ``t < n_tokens``; ``x`` fp16 ``[T, cols]``, ``out`` fp32."""

    T = x.shape[0] if n_tokens is None else int(n_tokens)
    if x.dtype != torch.float16 or out.dtype != torch.float32:
        raise TypeError("x must be fp16 and out fp32")
    bt = block_t or max(16, triton.next_power_of_2(T))
    if num_stages is None:   # Q6R loads two more tiles per super-block; two stages overflow 100 KB at T = 64
        num_stages = 2 if qt.qtype == K.GGML_Q4_K else 1
    nb = qt.cols // 256
    grid = (triton.cdiv(qt.rows, block_n),)
    p = qt.parts
    if qt.qtype == K.GGML_Q4_K:
        _q4r_gemm[grid](p["qs"], p["sm"].view(torch.uint8), p["dm"].view(torch.float16), x, out,
                        qt.rows, nb, T, x.stride(0), out.stride(0),
                        BLOCK_N=block_n, BLOCK_T=bt, ACCUMULATE=accumulate,
                        num_warps=num_warps, num_stages=num_stages)
    elif qt.qtype == K.GGML_Q6_K:
        _q6r_gemm[grid](p["ql"], p["qh"], p["sc"], p["d"], x, out,
                        qt.rows, nb, T, x.stride(0), out.stride(0),
                        BLOCK_N=block_n, BLOCK_T=bt, ACCUMULATE=accumulate,
                        num_warps=num_warps, num_stages=num_stages)
    else:
        raise NotImplementedError(f"batched GEMM for {K.QTYPES.get(qt.qtype, qt.qtype)}")
    return out
