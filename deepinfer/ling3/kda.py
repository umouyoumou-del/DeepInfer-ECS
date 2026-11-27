"""Kimi Delta Attention (KDA) in plain PyTorch: the reference for kernels and the autograd path for training.

Per head (key dim K, value dim V, state ``S`` of shape ``[K, V]``), token ``t``::

    q, k  = l2norm(q), l2norm(k)              # x / sqrt(sum(x^2) + 1e-6), q also * K**-0.5
    g     = lower_bound * sigmoid(exp(A_log) * (f + dt_bias))      (Ling: safe gate, lower_bound = -5)
          | -exp(A_log) * softplus(f + dt_bias)                       (without a lower bound)
    S     = diag(exp(g)) S                     # fine-grained (per key channel) decay
    u     = beta * (v - S^T k)
    S     = S + k u^T
    o     = S^T q

The chunked form (``kda_chunk``) is the WY representation of the same recurrence.  Inside a chunk with
inclusive cumulative log-decay ``G_t`` (<= 0) let ``k+ = k e^G``, ``k- = k e^-G``, ``q+ = q e^G``::

    A[t, s] = k+_t . k-_s  (s < t),       M[t, s] = q+_t . k-_s  (s <= t)
    U       = (I + diag(beta) A)^-1 diag(beta) (V - k+ S0)
    O       = q+ S0 + M U,                S_end = e^{G_last} S0 + (k e^{G_last - G})^T U

``e^-G`` grows like ``e^{|lower_bound| * chunk}``, so the factorised form needs a bounded gate; with
``lower_bound = -5`` a chunk of 16 keeps every factor below ``e^80`` (fp32 is safe up to ``e^88``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def kda_gate(f: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, lower_bound: float | None) -> torch.Tensor:
    """``f``: ``[..., H, D]`` raw gate projection -> fp32 log-decay ``[..., H, D]`` (<= 0)."""
    H, D = f.shape[-2], f.shape[-1]
    x = f.float() + dt_bias.float().view(H, D)
    a = A_log.float().reshape(H, 1).exp()
    if lower_bound is not None:
        return lower_bound * torch.sigmoid(a * x)
    return -a * F.softplus(x)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)


def short_conv(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor | None = None):
    """Causal depthwise conv (kernel W) + SiLU.

    ``x``: ``[B, T, C]``; ``weight``: ``[C, W]`` (or ``[C, 1, W]``); ``state``: ``[B, C, W - 1]`` holding the
    previous inputs (oldest first).  Returns ``(y [B, T, C], new_state)``.
    """
    w = weight.reshape(weight.shape[0], -1).float()
    C, W = w.shape
    B, T, _ = x.shape
    xt = x.float().transpose(1, 2)                                     # [B, C, T]
    prev = state.float() if state is not None else xt.new_zeros(B, C, W - 1)
    full = torch.cat([prev, xt], dim=-1)                               # [B, C, W-1+T]
    y = F.conv1d(full, w.unsqueeze(1), groups=C)                       # [B, C, T]
    new_state = full[..., -(W - 1):].contiguous()
    return F.silu(y).transpose(1, 2).to(x.dtype), new_state


def kda_recurrent(q, k, v, g, beta, state=None, scale=None):
    """Naive recurrence.  q/k ``[B, T, H, K]`` (already l2-normalised), v ``[B, T, H, V]``, g fp32 log-decay
    ``[B, T, H, K]``, beta ``[B, T, H]``, state ``[B, H, K, V]`` fp32.  Returns ``(o fp32, state)``."""
    B, T, H, K = q.shape
    scale = K ** -0.5 if scale is None else scale
    S = q.new_zeros(B, H, K, v.shape[-1], dtype=torch.float32) if state is None else state.float()
    q, k, v, beta = q.float() * scale, k.float(), v.float(), beta.float()
    outs = []
    for t in range(T):
        S = S * g[:, t].exp().unsqueeze(-1)
        u = beta[:, t].unsqueeze(-1) * (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S))
        S = S + k[:, t].unsqueeze(-1) * u.unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(outs, 1), S


def kda_chunk(q, k, v, g, beta, state=None, scale=None, chunk: int = 16):
    """Chunked KDA (same arguments as :func:`kda_recurrent`); differentiable, fp32 internally."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    S = q.new_zeros(B, H, K, V, dtype=torch.float32) if state is None else state.float()
    if float(g.min()) * chunk < -85.0:
        raise ValueError("gate too negative for the factorised chunk form; use a smaller chunk")
    pad = (-T) % chunk
    def prep(x, fill=0.0):
        x = x.float()
        if pad:
            x = F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad), value=fill)
        return x
    qf, kf, vf = prep(q) * scale, prep(k), prep(v)
    gf, bf = prep(g), prep(beta)                     # padded steps: no decay, beta 0 -> state unchanged
    N = (T + pad) // chunk
    # [B, H, N, C, ...]
    qf, kf, vf, gf = (x.view(B, N, chunk, H, -1).permute(0, 3, 1, 2, 4) for x in (qf, kf, vf, gf))
    bf = bf.view(B, N, chunk, H).permute(0, 3, 1, 2)
    G = gf.cumsum(-2)
    kp, km, qp = kf * G.exp(), kf * (-G).exp(), qf * G.exp()
    idx = torch.arange(chunk, device=q.device)
    strict = idx[:, None] > idx[None, :]
    incl = idx[:, None] >= idx[None, :]
    A = (kp @ km.transpose(-1, -2)).masked_fill(~strict, 0.0)
    Tm = torch.eye(chunk, device=q.device) + bf.unsqueeze(-1) * A
    Wk = torch.linalg.solve_triangular(Tm, bf.unsqueeze(-1) * kp, upper=False, unitriangular=True)
    Wv = torch.linalg.solve_triangular(Tm, bf.unsqueeze(-1) * vf, upper=False, unitriangular=True)
    M = (qp @ km.transpose(-1, -2)).masked_fill(~incl, 0.0)
    Glast = G[..., -1:, :]                                   # [B, H, N, 1, K]
    kdec = kf * (Glast - G).exp()                            # decay from each step to the chunk end (<= 1)
    dlast = Glast.squeeze(-2).exp()                          # [B, H, N, K]
    outs = []
    for n in range(N):
        U = Wv[:, :, n] - Wk[:, :, n] @ S                    # [B, H, C, V]
        outs.append(qp[:, :, n] @ S + M[:, :, n] @ U)
        S = dlast[:, :, n].unsqueeze(-1) * S + kdec[:, :, n].transpose(-1, -2) @ U
    o = torch.stack(outs, 2).permute(0, 2, 3, 1, 4).reshape(B, N * chunk, H, V)
    return o[:, :T], S


def kda_layer_core(q_raw, k_raw, v_raw, f_raw, b_raw, A_log, dt_bias, lower_bound, state=None, chunked=True,
                   chunk: int = 16):
    """Gate + l2norm + recurrence from raw (post-conv) projections ``[B, T, H, D]`` and beta logits ``[B, T, H]``."""
    g = kda_gate(f_raw, A_log, dt_bias, lower_bound)
    beta = torch.sigmoid(b_raw.float())
    q, k = l2norm(q_raw), l2norm(k_raw)
    fn = kda_chunk if (chunked and q.shape[1] > 1) else kda_recurrent
    kw = {"chunk": chunk} if fn is kda_chunk else {}
    return fn(q, k, v_raw, g, beta, state=state, **kw)


def gated_rmsnorm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """fla ``FusedRMSNormGated(activation='sigmoid')`` over the last dim: rmsnorm(x) * w * sigmoid(gate)."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    return y * torch.sigmoid(gate.float())
