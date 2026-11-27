"""Grouped MoE expert computation: dequantise a group of experts, then batch their tokens through two bmms.

The per-expert Python loop of :mod:`deepinfer.ling3.reference` is correct but costs one launch sequence per
expert (512 per layer).  Here the routed (token, slot) pairs are sorted by expert and processed in groups of
``group_experts``; inside a group every expert gets the same padded row capacity, so the group is one
``bmm`` of ``[Eg, cap, D] x [Eg, D, 2F]`` plus one of ``[Eg, cap, F] x [Eg, F, D]``.

Experts are visited in order of decreasing token count, so padding waste stays small even when routing is
unbalanced.  Weights are dequantised group by group, which also keeps only ``group_experts`` experts in bf16
at a time (a whole Ling-3.0 layer would be 6 GB).

Everything is differentiable w.r.t. ``x`` and the optional per-expert LoRA.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def grouped_moe(x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor,
                dequant: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
                n_experts: int, inter: int, limit: float | None = None,
                elora: dict | None = None, escale: float = 1.0, group_experts: int = 64,
                row_budget: int = 24576) -> torch.Tensor:
    """x ``[T, D]``; idx ``[T, k]`` expert ids; wts ``[T, k]`` fp32 weights.

    ``dequant(experts)`` returns ``(gate_up [n, 2F, D], down [n, D, F])`` for the given expert ids.
    ``elora`` holds ``ag/bg/au/bu/ad/bd`` stacked over all experts (shapes ``[E, r, D]`` / ``[E, F, r]`` …).
    """
    T, D = x.shape
    k = idx.shape[1]
    flat = idx.reshape(-1).long()
    counts = torch.bincount(flat, minlength=n_experts)
    perm = torch.argsort(flat, stable=True)
    off = torch.cumsum(counts, 0) - counts
    order = torch.argsort(counts, descending=True)
    wflat = wts.reshape(-1).float()
    out = torch.zeros(T, D, dtype=torch.float32, device=x.device)
    nz = int((counts > 0).sum())
    cnt_host = counts.tolist()
    g0 = 0
    while g0 < nz:
        cap = cnt_host[int(order[g0])]                                    # experts are sorted by count
        if cap == 0:
            break
        ge = max(1, min(group_experts, row_budget // cap, nz - g0))       # bound padded rows per group
        sel = order[g0:g0 + ge]
        g0 += ge
        ar = torch.arange(cap, device=x.device)
        pos = off[sel].unsqueeze(1) + ar.unsqueeze(0)                     # [Eg, cap] into perm
        valid = ar.unsqueeze(0) < counts[sel].unsqueeze(1)
        pair = perm[pos.clamp_(max=flat.numel() - 1)]                     # routed (token, slot) pair ids
        tok = torch.div(pair, k, rounding_mode="floor")
        xg = x[tok.reshape(-1)].view(sel.numel(), cap, D) * valid.unsqueeze(-1)
        w_gu, w_d = dequant(sel)
        gu = torch.bmm(xg, w_gu.transpose(1, 2))
        if elora is not None:
            def lora(name_a, name_b, inp):            # LoRA masters are fp32; compute in the activation dtype
                a = elora[name_a][sel].transpose(1, 2).to(inp.dtype)
                b = elora[name_b][sel].transpose(1, 2).to(inp.dtype)
                return torch.bmm(torch.bmm(inp, a), b)
            gu = gu + torch.cat([lora("ag", "bg", xg), lora("au", "bu", xg)], -1) * escale
        a, u = F.silu(gu[..., :inter].float()), gu[..., inter:].float()
        if limit is not None:
            a, u = a.clamp(max=limit), u.clamp(-limit, limit)
        act = (a * u).to(x.dtype)
        y = torch.bmm(act, w_d.transpose(1, 2))
        if elora is not None:
            y = y + lora("ad", "bd", act) * escale
        y = y.reshape(-1, D).float() * (wflat[pair.reshape(-1)] * valid.reshape(-1)).unsqueeze(-1)
        out = out.index_add(0, tok.reshape(-1), y)
    return out
