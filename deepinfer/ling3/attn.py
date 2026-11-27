"""Causal softmax attention for MLA prefill / training that works where SDPA does not.

MLA has qk head dim 192 and v head dim 128.  On some backends (MUSA muDNN) ``scaled_dot_product_attention``
rejects that combination, so :func:`causal_attention` tries SDPA once per (device type, dtype, shape class) and
otherwise runs a query-chunked matmul + fp32 softmax implementation (bounded memory, autograd-friendly).
Queries are the last ``T`` positions of ``S`` keys (bottom-right aligned causal mask).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_SDPA_OK: dict[tuple, bool] = {}


def _manual(q, k, v, scale: float, chunk: int) -> torch.Tensor:
    """q [B, H, T, Dq], k [B, H, S, Dq], v [B, H, S, Dv] -> [B, H, T, Dv]."""
    T, S = q.shape[2], k.shape[2]
    off = S - T
    outs = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        upto = off + e
        sc = torch.matmul(q[:, :, s:e], k[:, :, :upto].transpose(-1, -2)).float() * scale
        qi = off + torch.arange(s, e, device=q.device)
        mask = torch.arange(upto, device=q.device)[None, :] > qi[:, None]
        p = sc.masked_fill(mask, float("-inf")).softmax(-1).to(v.dtype)
        outs.append(torch.matmul(p, v[:, :, :upto]))
    return torch.cat(outs, 2)


def _sdpa(q, k, v, scale):
    """SDPA with v zero-padded to the qk head dim when they differ.

    MLA has qk 192 / v 128, which muDNN rejects; padding v with zeros is exact (attention weights depend
    only on q·k, and ``weights @ [v, 0]`` is ``[weights @ v, 0]``) and is what flash-attention paths do."""
    T, S = q.shape[2], k.shape[2]
    dq, dv = q.shape[-1], v.shape[-1]
    if dq != dv:
        v = F.pad(v, (0, dq - dv))
    if T == S:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
    else:
        mask = torch.arange(S, device=q.device)[None, :] <= (S - T + torch.arange(T, device=q.device))[:, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return out[..., :dv] if dq != dv else out


MAX_SCORE_BYTES = 1 << 30      # above this, queries are split so no backend materialises more fp32 scores


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, chunk: int = 1024,
                     use_sdpa: bool | None = None) -> torch.Tensor:
    """SDPA when it is verified to work for this (device, dtype, head-dim) class, else the chunked fallback.

    The first call per class compares SDPA with the fallback on a small slice: some backends (muDNN with
    qk 192 / v 128) log an error and return garbage instead of raising.

    A long prefill chunk over a long cache (4096 queries x 28K keys x 32 heads) would make a masked SDPA
    materialise ~15 GB of scores, so such calls are split into query blocks of bounded score size."""
    B, H, T, S = q.shape[0], q.shape[1], q.shape[2], k.shape[2]
    if B * H * T * S * 4 > MAX_SCORE_BYTES and T > 64:
        step = max(64, MAX_SCORE_BYTES // (B * H * S * 4))
        off = S - T
        return torch.cat([causal_attention(q[:, :, s:min(T, s + step)], k[:, :, :off + min(T, s + step)],
                                           v[:, :, :off + min(T, s + step)], scale, chunk, use_sdpa)
                          for s in range(0, T, step)], 2)
    key = (q.device.type, q.dtype, q.shape[-1], v.shape[-1], T == S)
    if use_sdpa is None:
        if key not in _SDPA_OK:
            n = min(T, 64)
            qs, ks, vs = q[:1, :, :n], k[:1, :, : S - T + n], v[:1, :, : S - T + n]
            try:
                with torch.no_grad():
                    ok = torch.allclose(_sdpa(qs, ks, vs, scale).float(), _manual(qs, ks, vs, scale, chunk).float(),
                                        rtol=2e-2, atol=2e-2)
            except RuntimeError:
                ok = False
            _SDPA_OK[key] = bool(ok)
        use_sdpa = _SDPA_OK[key]
    if use_sdpa:
        try:
            return _sdpa(q, k, v, scale)
        except RuntimeError:
            _SDPA_OK[key] = False
    return _manual(q, k, v, scale, chunk)
