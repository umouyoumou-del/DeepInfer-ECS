"""Triton kernels of the Ling-3.0 decode path (CUDA and MUSA ``mtgpu`` backends; TRITON_INTERPRET=1 on CPU).

* ``moe_int4``: int4 (compressed-tensors, symmetric, group G) expert GEMVs for a few tokens — gate|up with
  the (clamped) SwiGLU, then down with the routing weights.  Expert weights are addressed through per-layer
  pointer tables (int64 address of each expert's packed words and scales), so device-resident experts and
  zero-copy host experts (UVA views of pinned memory) run through the same code.
* ``kda_step``: one KDA token: causal-conv update + SiLU, q/k l2norm, gate, beta and the delta rule on a
  [K, BV] slice of the fp32 state per program (state updated in place, conv window rolled into a second buffer).
* ``route_topk``: router logits by GEMM, then sigmoid + bias + group-limited top-k + normalisation per token.

Rounding points mirror :mod:`deepinfer.ling3.reference` (bf16 projection outputs, fp32 recurrences).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ------------------------------------------------------------------------------------------------- MoE
@triton.jit
def _moe_gate_up_kernel(x_ptr, eid_ptr, qtab_ptr, stab_ptr, out_ptr, delta_ptr, D, F, K_TOP, limit,
                        G: tl.constexpr, BF: tl.constexpr, BK: tl.constexpr, HAS_LIMIT: tl.constexpr,
                        HAS_DELTA: tl.constexpr):
    pair = tl.program_id(0)                       # (token, slot) pair
    pf = tl.program_id(1)
    tok = pair // K_TOP
    e = tl.load(eid_ptr + pair).to(tl.int64)
    qb = tl.load(qtab_ptr + e).to(tl.pointer_type(tl.int32))
    sb = tl.load(stab_ptr + e).to(tl.pointer_type(tl.bfloat16))
    rows = pf * BF + tl.arange(0, BF)
    rmask = rows < F
    ks = tl.arange(0, BK)
    acc_g = tl.zeros((BF,), dtype=tl.float32)
    acc_u = tl.zeros((BF,), dtype=tl.float32)
    W8 = D // 8
    WG = D // G
    for k0 in range(0, D, BK):
        kk = k0 + ks
        km = kk < D
        m2 = rmask[:, None] & km[None, :]
        x = tl.load(x_ptr + tok * D + kk, mask=km, other=0.0).to(tl.float32)
        sh = ((kk % 8) * 4).to(tl.int32)
        wg = tl.load(qb + rows[:, None] * W8 + (kk // 8)[None, :], mask=m2, other=0)
        wu = tl.load(qb + (rows + F)[:, None] * W8 + (kk // 8)[None, :], mask=m2, other=0)
        sg = tl.load(sb + rows[:, None] * WG + (kk // G)[None, :], mask=m2, other=0.0).to(tl.float32)
        su = tl.load(sb + (rows + F)[:, None] * WG + (kk // G)[None, :], mask=m2, other=0.0).to(tl.float32)
        qg = (((wg >> sh[None, :]) & 15) - 8).to(tl.float32)
        qu = (((wu >> sh[None, :]) & 15) - 8).to(tl.float32)
        acc_g += tl.sum(qg * sg * x[None, :], axis=1)
        acc_u += tl.sum(qu * su * x[None, :], axis=1)
    g = acc_g.to(tl.bfloat16).to(tl.float32)      # projections are bf16 in the reference
    u = acc_u.to(tl.bfloat16).to(tl.float32)
    if HAS_DELTA:                                 # per-expert LoRA of gate|up, fp32 [pairs, 2F]
        g += tl.load(delta_ptr + pair * 2 * F + rows, mask=rmask, other=0.0)
        u += tl.load(delta_ptr + pair * 2 * F + F + rows, mask=rmask, other=0.0)
    a = g / (1.0 + tl.exp(-g))
    if HAS_LIMIT:
        a = tl.minimum(a, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
    tl.store(out_ptr + pair * F + rows, (a * u).to(tl.bfloat16), mask=rmask)


@triton.jit
def _moe_down_kernel(act_ptr, eid_ptr, w_ptr, qtab_ptr, stab_ptr, y_ptr, D, F, K_TOP,
                     G: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr):
    tok = tl.program_id(0)
    pd = tl.program_id(1)
    rows = pd * BD + tl.arange(0, BD)
    rmask = rows < D
    ks = tl.arange(0, BK)
    W8 = F // 8
    WG = F // G
    y = tl.zeros((BD,), dtype=tl.float32)
    for j in range(0, K_TOP):
        pair = tok * K_TOP + j
        e = tl.load(eid_ptr + pair).to(tl.int64)
        wt = tl.load(w_ptr + pair)
        qb = tl.load(qtab_ptr + e).to(tl.pointer_type(tl.int32))
        sb = tl.load(stab_ptr + e).to(tl.pointer_type(tl.bfloat16))
        acc = tl.zeros((BD,), dtype=tl.float32)
        for k0 in range(0, F, BK):
            kk = k0 + ks
            km = kk < F
            m2 = rmask[:, None] & km[None, :]
            a = tl.load(act_ptr + pair * F + kk, mask=km, other=0.0).to(tl.float32)
            sh = ((kk % 8) * 4).to(tl.int32)
            w = tl.load(qb + rows[:, None] * W8 + (kk // 8)[None, :], mask=m2, other=0)
            s = tl.load(sb + rows[:, None] * WG + (kk // G)[None, :], mask=m2, other=0.0).to(tl.float32)
            q = (((w >> sh[None, :]) & 15) - 8).to(tl.float32)
            acc += tl.sum(q * s * a[None, :], axis=1)
        y += acc.to(tl.bfloat16).to(tl.float32) * wt
    tl.store(y_ptr + tok * D + rows, y, mask=rmask)


def expert_lora_delta(el: dict, eids: torch.Tensor, inp: torch.Tensor, na: str, nb: str, scale: float):
    """Per-(token, slot) LoRA ``scale * B_e A_e inp``: ``inp`` [P, n] for pairs routed to ``eids`` [P]."""
    a = el[na].index_select(0, eids).float()                       # [P, r, n]
    b = el[nb].index_select(0, eids).float()                       # [P, out, r]
    return torch.bmm(b, torch.bmm(a, inp.float().unsqueeze(-1))).squeeze(-1) * scale


def moe_int4(x: torch.Tensor, eids: torch.Tensor, weights: torch.Tensor, gu_qtab: torch.Tensor,
             gu_stab: torch.Tensor, d_qtab: torch.Tensor, d_stab: torch.Tensor, F: int, group: int,
             limit: float | None, lora: tuple[dict, float] | None = None) -> torch.Tensor:
    """x [T, D] bf16; eids [T, k]; weights [T, k] fp32; *_tab int64 [E] addresses -> y [T, D] fp32.

    ``lora = (expert_lora, scale)`` adds the per-expert LoRA (``ag/bg/au/bu/ad/bd`` stacked over experts, as the
    trainer stores them): gate|up deltas go into the kernel before the SwiGLU, the down delta is added after."""
    T, D = x.shape
    k = eids.shape[1]
    eid = eids.reshape(-1).to(torch.int32).contiguous()
    act = torch.empty(T * k, F, device=x.device, dtype=torch.bfloat16)
    delta = None
    if lora is not None:
        el, s = lora
        e64 = eids.reshape(-1).long().contiguous()                 # MUSA mis-reads strided index tensors
        xr = x.repeat_interleave(k, 0) if T > 1 else x.expand(k, D)
        delta = torch.cat([expert_lora_delta(el, e64, xr, "ag", "bg", s),
                           expert_lora_delta(el, e64, xr, "au", "bu", s)], -1).contiguous()
    BF = 32
    BK = min(128, triton.next_power_of_2(D))
    _moe_gate_up_kernel[(T * k, triton.cdiv(F, BF))](
        x.contiguous(), eid, gu_qtab, gu_stab, act, delta if delta is not None else act, D, F, k,
        float(limit or 0.0), G=group, BF=BF, BK=BK, HAS_LIMIT=limit is not None, HAS_DELTA=delta is not None)
    y = torch.empty(T, D, device=x.device, dtype=torch.float32)
    BD = 32
    BKF = min(128, triton.next_power_of_2(F))
    w = weights.reshape(-1).float().contiguous()
    _moe_down_kernel[(T, triton.cdiv(D, BD))](
        act, eid, w, d_qtab, d_stab, y, D, F, k, G=group, BD=BD, BK=BKF)
    if lora is not None:
        dd = expert_lora_delta(el, e64, act, "ad", "bd", s)        # [P, D]
        y += (dd * w.unsqueeze(1)).view(T, k, D).sum(1)
    return y


def pointer_table(t: torch.Tensor, device) -> torch.Tensor:
    """int64 address of each leading-dim slice of ``t`` (a device tensor or a UVA view of pinned memory)."""
    stride = t.stride(0) * t.element_size()
    base = t.data_ptr()
    return torch.tensor([base + i * stride for i in range(t.shape[0])], dtype=torch.int64, device=device)


# ------------------------------------------------------------------------------------------------- KDA
@triton.jit
def _kda_step_kernel(qkv_ptr, f_ptr, b_ptr, conv_ptr, conv_out_ptr, cw_ptr, alog_ptr, dtb_ptr, s_ptr, o_ptr,
                     P, lower_bound, scale,
                     K: tl.constexpr, BV: tl.constexpr, W: tl.constexpr, USE_LB: tl.constexpr):
    """One token.  qkv [3, P] raw projections; conv [3, P, W-1] (oldest first) -> conv_out (rolled window);
    cw [3, P, W]; state [H, K, K] fp32 (in place: each program owns a [K, BV] slice); o [P] fp32."""
    h = tl.program_id(0)
    pv = tl.program_id(1)
    kd = tl.arange(0, K)
    vd = pv * BV + tl.arange(0, BV)
    ck = h * K + kd
    cv = h * K + vd
    WM: tl.constexpr = W - 1
    q = tl.load(cw_ptr + ck * W + WM).to(tl.float32) * tl.load(qkv_ptr + ck).to(tl.float32)
    k = tl.load(cw_ptr + (P + ck) * W + WM).to(tl.float32) * tl.load(qkv_ptr + P + ck).to(tl.float32)
    v = tl.load(cw_ptr + (2 * P + cv) * W + WM).to(tl.float32) * tl.load(qkv_ptr + 2 * P + cv).to(tl.float32)
    for j in tl.static_range(WM):
        q += tl.load(cw_ptr + ck * W + j).to(tl.float32) * tl.load(conv_ptr + ck * WM + j).to(tl.float32)
        k += tl.load(cw_ptr + (P + ck) * W + j).to(tl.float32) * tl.load(conv_ptr + (P + ck) * WM + j).to(tl.float32)
        v += tl.load(cw_ptr + (2 * P + cv) * W + j).to(tl.float32) * \
            tl.load(conv_ptr + (2 * P + cv) * WM + j).to(tl.float32)
    q = (q / (1.0 + tl.exp(-q))).to(tl.bfloat16).to(tl.float32)     # conv output is bf16 in the reference
    k = (k / (1.0 + tl.exp(-k))).to(tl.bfloat16).to(tl.float32)
    v = (v / (1.0 + tl.exp(-v))).to(tl.bfloat16).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * scale
    k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
    a = tl.exp(tl.load(alog_ptr + h).to(tl.float32))
    fx = tl.load(f_ptr + ck).to(tl.float32) + tl.load(dtb_ptr + ck).to(tl.float32)
    if USE_LB:
        g = lower_bound * tl.sigmoid(a * fx)
    else:
        g = -a * tl.where(fx > 20.0, fx, tl.log(1.0 + tl.exp(fx)))
    beta = tl.sigmoid(tl.load(b_ptr + h).to(tl.float32))
    sp = s_ptr + h * K * K + kd[:, None] * K + vd[None, :]
    S = tl.load(sp) * tl.exp(g)[:, None]
    err = v - tl.sum(S * k[:, None], 0)
    S += k[:, None] * (beta * err)[None, :]
    tl.store(sp, S)
    tl.store(o_ptr + cv, tl.sum(S * q[:, None], 0))
    if pv == 0:                                    # q / k windows: one writer per head
        for j in tl.static_range(WM - 1):
            tl.store(conv_out_ptr + ck * WM + j, tl.load(conv_ptr + ck * WM + j + 1))
            tl.store(conv_out_ptr + (P + ck) * WM + j, tl.load(conv_ptr + (P + ck) * WM + j + 1))
        tl.store(conv_out_ptr + ck * WM + WM - 1, tl.load(qkv_ptr + ck))
        tl.store(conv_out_ptr + (P + ck) * WM + WM - 1, tl.load(qkv_ptr + P + ck))
    for j in tl.static_range(WM - 1):
        tl.store(conv_out_ptr + (2 * P + cv) * WM + j, tl.load(conv_ptr + (2 * P + cv) * WM + j + 1))
    tl.store(conv_out_ptr + (2 * P + cv) * WM + WM - 1, tl.load(qkv_ptr + 2 * P + cv))


def kda_step(qkv: torch.Tensor, f: torch.Tensor, b: torch.Tensor, conv: torch.Tensor, conv_out: torch.Tensor,
             conv_w: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, state: torch.Tensor,
             lower_bound: float | None, BV: int = 32) -> torch.Tensor:
    """Single-token KDA.  qkv [3, P] bf16 raw projections, f [P], b [H]; conv [3, P, W-1] -> conv_out (the
    caller swaps the buffers); conv_w [3, P, W]; state [H, K, K] fp32 (in place).  Returns o [P] fp32."""
    H, K, _ = state.shape
    P = H * K
    W = conv_w.shape[-1]
    BV = min(BV, K)
    o = torch.empty(P, device=qkv.device, dtype=torch.float32)
    _kda_step_kernel[(H, K // BV)](qkv, f, b, conv, conv_out, conv_w, A_log, dt_bias, state, o, P,
                                   float(lower_bound or 0.0), K ** -0.5, K=K, BV=BV, W=W,
                                   USE_LB=lower_bound is not None)
    return o


# ------------------------------------------------------------------------------------------------- router
@triton.jit
def _route_kernel(logit_ptr, bias_ptr, idx_ptr, wt_ptr, scaling,
                  E: tl.constexpr, NG: tl.constexpr, TG: tl.constexpr, TOPK: tl.constexpr, NORM: tl.constexpr):
    tok = tl.program_id(0)
    es = tl.arange(0, E)
    score = tl.sigmoid(tl.load(logit_ptr + tok * E + es).to(tl.float32))
    sel = score + tl.load(bias_ptr + es).to(tl.float32)
    GS: tl.constexpr = E // NG
    grp = es // GS
    neg = float("-inf")
    gidx = tl.arange(0, NG)
    gsc = tl.zeros((NG,), dtype=tl.float32)
    for gi in tl.static_range(NG):                 # group score = sum of its two best experts
        v = tl.where(grp == gi, sel, neg)
        i1 = tl.argmax(v, 0)
        m1 = tl.max(v, 0)
        m2 = tl.max(tl.where(es == i1, neg, v), 0)
        gsc = tl.where(gidx == gi, m1 + m2, gsc)
    keep = grp < 0
    for _ in tl.static_range(TG):
        gb = tl.argmax(gsc, 0)
        keep = keep | (grp == gb)
        gsc = tl.where(gidx == gb, neg, gsc)
    cand = tl.where(keep, sel, neg)
    slots = tl.arange(0, TOPK)
    picks_i = tl.zeros((TOPK,), dtype=tl.int32)
    picks_w = tl.zeros((TOPK,), dtype=tl.float32)
    for s in tl.static_range(TOPK):
        best = tl.argmax(cand, 0)
        wv = tl.sum(tl.where(es == best, score, 0.0), 0)
        picks_i = tl.where(slots == s, best.to(tl.int32), picks_i)
        picks_w = tl.where(slots == s, wv, picks_w)
        cand = tl.where(es == best, neg, cand)
    if NORM:
        picks_w = picks_w / (tl.sum(picks_w, 0) + 1e-20)
    tl.store(idx_ptr + tok * TOPK + slots, picks_i)
    tl.store(wt_ptr + tok * TOPK + slots, picks_w * scaling)


def route_topk(x: torch.Tensor, gate_w32: torch.Tensor, bias: torch.Tensor, n_group: int, topk_group: int,
               top_k: int, scaling: float, norm: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """x [T, D]; gate_w32 [E, D] fp32; bias [E] -> (idx [T, k] int32, weights [T, k] fp32)."""
    logits = x.float() @ gate_w32.t()
    T, E = logits.shape
    idx = torch.empty(T, top_k, device=x.device, dtype=torch.int32)
    wt = torch.empty(T, top_k, device=x.device, dtype=torch.float32)
    _route_kernel[(T,)](logits.contiguous(), bias.float().contiguous(), idx, wt, float(scaling),
                        E=E, NG=n_group, TG=topk_group, TOPK=top_k, NORM=norm)
    return idx, wt
