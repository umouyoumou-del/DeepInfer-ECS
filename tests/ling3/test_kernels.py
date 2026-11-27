"""Parity of the Ling-3.0 Triton decode kernels with the reference ops.

Runs on CUDA / MUSA; on CPU only with TRITON_INTERPRET=1 (and triton installed); otherwise skipped.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

triton = pytest.importorskip("triton")

from deepinfer.ling3.config import Ling3Config  # noqa: E402
from deepinfer.ling3.int4 import dequant_int4, quantize_int4  # noqa: E402
from deepinfer.ling3.kda import kda_gate, kda_recurrent, l2norm, short_conv  # noqa: E402
from deepinfer.ling3.reference import route  # noqa: E402


def _device():
    try:
        import torch_musa  # noqa: F401
        if torch.musa.is_available():
            return torch.device("musa")
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    pytest.skip("no accelerator and TRITON_INTERPRET != 1")


DEV = None


@pytest.fixture(scope="module", autouse=True)
def _dev():
    global DEV
    DEV = _device()


def _experts(E, F_, D, gen, group=32):
    gu = torch.randn(E, 2 * F_, D, generator=gen) * D ** -0.5
    dn = torch.randn(E, D, F_, generator=gen) * F_ ** -0.5
    gq, gs = quantize_int4(gu, group)
    dq, ds = quantize_int4(dn, group)
    return gq, gs, dq, ds


@pytest.mark.parametrize("T,D,F_,E,k,limit", [(3, 64, 32, 16, 4, None), (2, 64, 32, 16, 4, 0.05),
                                             (1, 2560, 768, 24, 8, 4.0)])
def test_moe_int4_matches_reference(T, D, F_, E, k, limit):
    from deepinfer.ling3.kernels import moe_int4, pointer_table
    if D > 256 and DEV.type == "cpu":
        pytest.skip("large shape only on an accelerator")
    gen = torch.Generator().manual_seed(T * 7 + E)
    gq, gs, dq, ds = _experts(E, F_, D, gen)
    x = (torch.randn(T, D, generator=gen)).to(torch.bfloat16)
    eids = torch.stack([torch.randperm(E, generator=gen)[:k] for _ in range(T)])
    wts = torch.rand(T, k, generator=gen)
    # reference (dequant + bf16 linear + clamped SwiGLU + weighted sum)
    wgu = dequant_int4(gq, gs, 32, torch.float32)
    wd = dequant_int4(dq, ds, 32, torch.float32)
    ref = torch.zeros(T, D)
    for t in range(T):
        for j in range(k):
            e = int(eids[t, j])
            gu = (x[t].float() @ wgu[e].t()).to(torch.bfloat16).float()
            a, u = F.silu(gu[:F_]), gu[F_:]
            if limit is not None:
                a, u = a.clamp(max=limit), u.clamp(-limit, limit)
            h = (a * u).to(torch.bfloat16).float()
            ref[t] += (h @ wd[e].t()).to(torch.bfloat16).float() * wts[t, j]
    tabs = [t.to(DEV) for t in (gq, gs, dq, ds)]
    y = moe_int4(x.to(DEV), eids.to(DEV), wts.to(DEV), pointer_table(tabs[0], DEV), pointer_table(tabs[1], DEV),
                 pointer_table(tabs[2], DEV), pointer_table(tabs[3], DEV), F_, 32, limit)
    torch.testing.assert_close(y.cpu(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()) / 10)


@pytest.mark.parametrize("H,K", [(2, 32), (32, 128)])
def test_kda_step_matches_reference(H, K):
    from deepinfer.ling3.kernels import kda_step
    if K > 32 and DEV.type == "cpu":
        pytest.skip("large shape only on an accelerator")
    gen = torch.Generator().manual_seed(H)
    P, W = H * K, 4
    qkv = (torch.randn(3, P, generator=gen)).to(torch.bfloat16)
    f = torch.randn(P, generator=gen).to(torch.bfloat16)
    b = torch.randn(H, generator=gen).to(torch.bfloat16)
    conv = torch.randn(3, P, W - 1, generator=gen).to(torch.bfloat16)
    cw = (torch.randn(3, P, W, generator=gen) * 0.5).to(torch.bfloat16)
    A_log = torch.log(torch.empty(H).uniform_(1, 16, generator=gen))
    dt = torch.randn(P, generator=gen) * 0.5
    S0 = torch.randn(H, K, K, generator=gen) * 0.1
    # reference
    outs, states = [], []
    for c in range(3):
        y, st = short_conv(qkv[c].view(1, 1, P), cw[c].view(P, 1, W), conv[c].float().view(1, P, W - 1))
        outs.append(y.view(P))
        states.append(st.view(P, W - 1))
    q, k, v = (o.view(1, 1, H, K) for o in outs)
    g = kda_gate(f.view(1, 1, H, K), A_log, dt, -5.0)
    beta = torch.sigmoid(b.float()).view(1, 1, H)
    o_ref, s_ref = kda_recurrent(l2norm(q), l2norm(k), v.float(), g, beta, state=S0.unsqueeze(0))
    # kernel
    conv_d, conv_out = conv.to(DEV), torch.empty_like(conv).to(DEV)
    state = S0.clone().to(DEV)
    o = kda_step(qkv.to(DEV), f.to(DEV), b.to(DEV), conv_d, conv_out, cw.to(DEV), A_log.to(DEV), dt.to(DEV), state,
                 -5.0)
    # fp32 sums in a different order can flip a bf16 rounding of a conv output; compare in norm
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())  # noqa: E731
    assert rel(o.cpu(), o_ref.view(P)) < 1e-4
    assert rel(state.cpu(), s_ref[0]) < 1e-4
    torch.testing.assert_close(conv_out.cpu().float(), torch.stack(states).float())


@pytest.mark.parametrize("E,NG,TG,K_", [(16, 4, 2, 4), (512, 8, 4, 8)])
def test_route_topk_matches_reference(E, NG, TG, K_):
    from deepinfer.ling3.kernels import route_topk
    gen = torch.Generator().manual_seed(E)
    D = 64
    cfg = Ling3Config(num_experts=E, n_group=NG, topk_group=TG, num_experts_per_tok=K_, hidden_size=D)
    x = torch.randn(5, D, generator=gen).to(torch.bfloat16)
    w = torch.randn(E, D, generator=gen) * D ** -0.5
    bias = torch.randn(E, generator=gen) * 0.05
    idx_r, wt_r = route(x, w, bias, cfg)
    idx, wt = route_topk(x.to(DEV), w.to(DEV), bias.to(DEV), NG, TG, K_, cfg.routed_scaling_factor)
    order_r, order = idx_r.sort(-1), idx.cpu().long().sort(-1)
    assert torch.equal(order_r.values, order.values)
    torch.testing.assert_close(wt.cpu().gather(1, order.indices), wt_r.gather(1, order_r.indices),
                               rtol=1e-5, atol=1e-6)


def test_triton_int4_dequant_matches_torch():
    if DEV.type == "cpu":
        pytest.skip("the Triton path is only used on an accelerator")
    from deepinfer.ling3.runtime import int4_dequant
    gen = torch.Generator().manual_seed(9)
    w = torch.randn(6, 96, 256, generator=gen)
    q, s = quantize_int4(w, 32)
    ref = dequant_int4(q, s, 32, torch.bfloat16)
    out = int4_dequant(q.to(DEV), s.to(DEV), 32, torch.bfloat16)
    assert torch.equal(out.cpu(), ref)


@pytest.mark.parametrize("T,D,F_,E,k,limit", [(3, 64, 32, 16, 4, None), (1, 64, 32, 16, 4, 0.05),
                                             (1, 2560, 768, 24, 8, 4.0)])
def test_moe_int4_with_expert_lora_matches_reference(T, D, F_, E, k, limit):
    """The fused kernels plus per-expert LoRA (gate|up delta before the SwiGLU, down delta after)."""
    from deepinfer.ling3.kernels import moe_int4, pointer_table
    if D > 256 and DEV.type == "cpu":
        pytest.skip("large shape only on an accelerator")
    gen = torch.Generator().manual_seed(T * 11 + E)
    gq, gs, dq, ds = _experts(E, F_, D, gen)
    r, s = 4, 2.0
    el = {"ag": torch.randn(E, r, D, generator=gen) * D ** -0.5, "bg": torch.randn(E, F_, r, generator=gen) * 0.05,
          "au": torch.randn(E, r, D, generator=gen) * D ** -0.5, "bu": torch.randn(E, F_, r, generator=gen) * 0.05,
          "ad": torch.randn(E, r, F_, generator=gen) * F_ ** -0.5, "bd": torch.randn(E, D, r, generator=gen) * 0.05}
    x = (torch.randn(T, D, generator=gen)).to(torch.bfloat16)
    eids = torch.stack([torch.randperm(E, generator=gen)[:k] for _ in range(T)])
    wts = torch.rand(T, k, generator=gen)
    wgu = dequant_int4(gq, gs, 32, torch.float32)
    wd = dequant_int4(dq, ds, 32, torch.float32)
    ref = torch.zeros(T, D)
    for t in range(T):
        for j in range(k):
            e = int(eids[t, j])
            xf = x[t].float()
            gu = (xf @ wgu[e].t()).to(torch.bfloat16).float()
            gu = gu + s * torch.cat([el["bg"][e] @ (el["ag"][e] @ xf), el["bu"][e] @ (el["au"][e] @ xf)])
            a, u = F.silu(gu[:F_]), gu[F_:]
            if limit is not None:
                a, u = a.clamp(max=limit), u.clamp(-limit, limit)
            h = (a * u).to(torch.bfloat16).float()
            y = (h @ wd[e].t()).to(torch.bfloat16).float() + s * (el["bd"][e] @ (el["ad"][e] @ h))
            ref[t] += y * wts[t, j]
    tabs = [t.to(DEV) for t in (gq, gs, dq, ds)]
    eld = {n: v.to(DEV, torch.bfloat16) for n, v in el.items()}
    y = moe_int4(x.to(DEV), eids.to(DEV), wts.to(DEV), pointer_table(tabs[0], DEV), pointer_table(tabs[1], DEV),
                 pointer_table(tabs[2], DEV), pointer_table(tabs[3], DEV), F_, 32, limit, lora=(eld, s))
    torch.testing.assert_close(y.cpu(), ref, rtol=3e-2, atol=3e-2 * float(ref.abs().max()) / 10)
    base = moe_int4(x.to(DEV), eids.to(DEV), wts.to(DEV), pointer_table(tabs[0], DEV), pointer_table(tabs[1], DEV),
                    pointer_table(tabs[2], DEV), pointer_table(tabs[3], DEV), F_, 32, limit)
    assert float((base.cpu() - ref).norm()) > 0.05 * float(ref.norm())        # the LoRA is not negligible here
