"""Fused delta-net / attention decode kernels vs. plain PyTorch math (Qwen3.5-9B and Qwen3.8-27B shapes)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cupy")

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("CUDA required", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

from deepinfer.qwen35 import kernels as K  # noqa: E402
from deepinfer.qwen35 import ops  # noqa: E402

DEV = "cuda"
GDN_SHAPES = [ops.GdnShape(16, 32), ops.GdnShape(16, 48)]
ATT_SHAPES = [ops.AttnShape(16, 4), ops.AttnShape(24, 4)]


def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _gdn_reference(qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w, eps, S, conv, shape: ops.GdnShape):
    """Returns per-token gated outputs [T, nv * 128] and states after every token."""
    T = qkv.shape[0]
    nk, nv = shape.nk, shape.nv
    S = S.clone().double()
    hist = conv.clone().double()                        # [3, conv_dim]
    outs, states, convs = [], [], []
    for t in range(T):
        window = torch.cat([hist, qkv[t:t + 1].double()], 0)        # [4, conv_dim]
        y = F.silu((window.T * convw.double()).sum(-1))              # [conv_dim]
        hist = window[1:]
        q = y[:nk * 128].view(nk, 128)
        k = y[nk * 128:2 * nk * 128].view(nk, 128)
        v = y[2 * nk * 128:].view(nv, 128)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q, k = q.repeat(nv // nk, 1), k.repeat(nv // nk, 1)          # value head h -> key head h % nk
        g = ssm_a.double() * F.softplus(araw[t].double() + dt_bias.double())
        decay = g.exp()[:, None, None]
        beta = torch.sigmoid(braw[t].double())[:, None]
        S = S * decay
        kv = (S * k[:, :, None]).sum(1)
        delta = (v - kv) * beta
        S = S + k[:, :, None] * delta[:, None, :]
        o = (S * q[:, :, None]).sum(1)                                # [nv, 128]
        o = _rms(o, norm_w.double(), eps) * F.silu(z[t].double().view(nv, 128))
        outs.append(o.reshape(nv * 128))
        states.append(S.clone())
        convs.append(hist.clone())
    return torch.stack(outs).float(), states, convs


def _gdn_inputs(g, n, shape: ops.GdnShape, half: bool = False):
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g, device=DEV) * scale  # noqa: E731
    qkv, z = rnd(n, shape.conv_dim), rnd(n, shape.value_dim)
    braw, araw = rnd(n, shape.nv), rnd(n, shape.nv)
    if half:
        qkv, z, braw, araw = qkv.half(), z.half(), braw.half(), araw.half()
    convw = rnd(shape.conv_dim, 4, scale=0.5)
    ssm_a = -torch.rand(shape.nv, generator=g, device=DEV) * 4 - 0.1
    dt_bias = rnd(shape.nv, scale=0.5)
    norm_w = torch.rand(128, generator=g, device=DEV) + 0.5
    return qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w


@pytest.mark.parametrize("shape", GDN_SHAPES, ids=lambda s: f"k{s.nk}v{s.nv}")
@pytest.mark.parametrize("T", [1, 2])
def test_gdn_step_matches_reference(T, shape):
    g = torch.Generator(device=DEV).manual_seed(T + shape.nv)
    qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w = _gdn_inputs(g, T, shape)
    slots = ops.Slots()
    S = torch.zeros(slots.nss, shape.nv, 128, 128, device=DEV)
    conv = torch.zeros(slots.nsc, 3, shape.conv_dim, device=DEV)
    c0 = 4                                              # slot counter: state slot 0, conv slot 1
    S[c0 % slots.nss] = torch.randn(shape.nv, 128, 128, generator=g, device=DEV) * 0.1
    conv[c0 % slots.nsc] = torch.randn(3, shape.conv_dim, generator=g, device=DEV)
    S0, conv0 = S[c0 % slots.nss].clone(), conv[c0 % slots.nsc].clone()   # the state slot is reused at T = 2
    ctl = torch.tensor([c0, 0, 0, 0], dtype=torch.int32, device=DEV)
    act = K.Act8(4, shape.value_dim, DEV)
    ops.gdn_step(T, qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w, 1e-6, S, conv, ctl, act, shape, slots)
    torch.cuda.synchronize()
    ref, states, convs = _gdn_reference(qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w, 1e-6, S0, conv0, shape)
    got = act.dequant(T)
    tol = ref.abs().amax(-1, keepdim=True) / 60
    assert ((got - ref).abs() <= tol).all()
    for t in range(T):
        assert torch.allclose(S[(c0 + 1 + t) % slots.nss].double(), states[t], rtol=1e-4, atol=1e-5)
        assert torch.allclose(conv[(c0 + 1 + t) % slots.nsc].double(), convs[t], rtol=1e-6, atol=1e-6)


def _rope_neox(x, pos, dim, base):
    half = dim // 2
    inv = base ** (-2.0 * torch.arange(half, device=x.device, dtype=torch.float64) / dim)
    ang = pos * inv
    c, s = ang.cos(), ang.sin()
    out = x.clone()
    a, b = x[..., :half], x[..., half:dim]
    out[..., :half] = a * c - b * s
    out[..., half:dim] = b * c + a * s
    return out


def _q8_rows(x: torch.Tensor):
    """q8_0-style rounding of [n, nkv, 256] rows: int8 values and fp16 scales per 32."""
    blk = x.view(*x.shape[:-1], 8, 32)
    d = (blk.abs().amax(-1) / 127).half()
    q = torch.where(d[..., None] > 0, torch.round(blk / d.float()[..., None]), torch.zeros_like(blk))
    return q.to(torch.int8).view_as(x), d


@pytest.mark.parametrize("q8", [False, True], ids=["f16", "q8"])
@pytest.mark.parametrize("shape", ATT_SHAPES, ids=lambda s: f"q{s.nq}kv{s.nkv}")
@pytest.mark.parametrize("T", [1, 2, 4])
@pytest.mark.parametrize("prior", [0, 37, 300])
def test_attention_decode_matches_reference(T, prior, shape, q8):
    g = torch.Generator(device=DEV).manual_seed(100 + T + prior + shape.nq)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g, device=DEV) * scale  # noqa: E731
    ctx = 512
    nq, nkv, G = shape.nq, shape.nkv, shape.group
    eps, base, rope_dim = 1e-6, 1.0e7, 64
    kv = ops.KVCache.alloc(ctx, nkv, q8, DEV)
    k0, v0 = rnd(prior, nkv, 256), rnd(prior, nkv, 256)
    if q8:
        (kv.k[:prior], kv.ks[:prior]), (kv.v[:prior], kv.vs[:prior]) = _q8_rows(k0), _q8_rows(v0)
    else:
        kv.k[:prior], kv.v[:prior] = k0.half(), v0.half()
    qg, kr, vr = rnd(T, nq * 512), rnd(T, nkv * 256), rnd(T, nkv * 256)
    qnw, knw = torch.rand(256, generator=g, device=DEV) + 0.5, torch.rand(256, generator=g, device=DEV) + 0.5
    ctl = torch.tensor([0, prior], dtype=torch.int32, device=DEV)
    q_out = torch.empty(T, nq, 256, device=DEV)
    ops.attn_prep(T, qg, kr, vr, qnw, knw, eps, base, rope_dim, ctl, q_out, kv, shape)
    chunk, nsplit = 32, 6
    pm, pl, po = ops.attn_workspace(nsplit, DEV, shape)
    ops.attn_decode(T, q_out, kv, ctl, chunk, nsplit, 256, pm, pl, po, shape)
    act = K.Act8(4, nq * 256, DEV)
    ops.attn_combine(T, pm, pl, po, nsplit, qg, act, shape)
    torch.cuda.synchronize()

    # reference
    pos = torch.arange(prior, prior + T, device=DEV, dtype=torch.float64)[:, None, None]
    q = _rms(qg.view(T, nq, 512)[:, :, :256].double(), qnw.double(), eps)
    gate = qg.view(T, nq, 512)[:, :, 256:].double()
    k = _rms(kr.view(T, nkv, 256).double(), knw.double(), eps)
    q = _rope_neox(q, pos, rope_dim, base)
    k = _rope_neox(k, pos, rope_dim, base)
    kc, vc = kv.fp16(prior + T)                                           # what the cache holds, as fp16
    keys, vals = kc.double(), vc.double()
    if q8:   # new rows quantized like llama.cpp's q8_0; the old ones were stored that way above
        assert torch.allclose(keys[prior:], k, atol=float(k.abs().max()) / 100)
        assert torch.allclose(vals[prior:], vr.view(T, nkv, 256).double(), atol=float(vr.abs().max()) / 100)
    else:
        assert torch.allclose(keys[prior:], k.half().double(), atol=2e-3)
        assert torch.allclose(vals[prior:], vr.view(T, nkv, 256).half().double(), atol=2e-3)
    outs = []
    for t in range(T):
        n = prior + t + 1
        kk = keys[:n].repeat_interleave(G, dim=1)                         # [n, nq, 256]
        vv = vals[:n].repeat_interleave(G, dim=1)
        sc = torch.einsum("hd,nhd->hn", q[t], kk) / math.sqrt(256)
        p = torch.softmax(sc, -1)
        o = torch.einsum("hn,nhd->hd", p, vv) * torch.sigmoid(gate[t])
        outs.append(o.reshape(nq * 256))
    ref = torch.stack(outs).float()
    got = act.dequant(T)
    tol = ref.abs().amax(-1, keepdim=True) / 60 + 1e-3
    assert ((got - ref).abs() <= tol).all(), float((got - ref).abs().max())


@pytest.mark.parametrize("shape", GDN_SHAPES, ids=lambda s: f"k{s.nk}v{s.nv}")
@pytest.mark.parametrize("n", [1, 2, 37])
def test_gdn_prefill_three_pass_matches_reference(n, shape):
    g = torch.Generator(device=DEV).manual_seed(50 + n + shape.nv)
    qkv, z, braw, araw, convw, ssm_a, dt_bias, norm_w = _gdn_inputs(g, n, shape, half=True)
    slots = ops.Slots()
    S = torch.zeros(slots.nss, shape.nv, 128, 128, device=DEV)
    c0 = 5                                              # state slot 1
    S[c0 % slots.nss] = torch.randn(shape.nv, 128, 128, generator=g, device=DEV) * 0.1
    hist = torch.randn(3, shape.conv_dim, generator=g, device=DEV)
    S0 = S[c0 % slots.nss].clone()
    ctl = torch.tensor([c0, 0, 0, 0], dtype=torch.int32, device=DEV)
    out = torch.empty(n, shape.value_dim, dtype=torch.float16, device=DEV)
    ws = ops.gdn_workspace(n, DEV, shape)
    ops.gdn_prefill3(n, qkv, z, braw, araw, convw, hist, ssm_a, dt_bias, norm_w, 1e-6, S, ctl, out, ws, shape, slots)
    torch.cuda.synchronize()
    ref, states, _ = _gdn_reference(qkv.float(), z.float(), braw.float(), araw.float(), convw, ssm_a, dt_bias,
                                    norm_w, 1e-6, S0, hist, shape)
    assert torch.allclose(out.float(), ref, atol=2e-3 + 2e-3 * float(ref.abs().max()), rtol=1e-2)
    assert torch.allclose(S[c0 % slots.nss].double(), states[-1], rtol=1e-4, atol=1e-5)


def test_mtp_concat_any_hidden():
    g = torch.Generator(device=DEV).manual_seed(11)
    for D in (4096, 5120):
        e, x = torch.randn(2, D, generator=g, device=DEV), torch.randn(2, D, generator=g, device=DEV) * 3
        en, on, hn = (torch.rand(D, generator=g, device=DEV) + 0.5 for _ in range(3))
        cat = torch.empty(2, 2 * D, device=DEV)
        ops.mtp_concat(2, e, x, en, on, hn, 1e-6, cat)
        ref = torch.cat([_rms(e, en, 1e-6), _rms(_rms(x, on, 1e-6), hn, 1e-6)], -1)
        assert torch.allclose(cat, ref, atol=1e-5, rtol=1e-4)


def test_prefill_helpers():
    g = torch.Generator(device=DEV).manual_seed(9)
    x = torch.randn(5, 4096, generator=g, device=DEV) * 3
    w = torch.rand(4096, generator=g, device=DEV) + 0.5
    out = torch.empty(5, 4096, dtype=torch.float16, device=DEV)
    ops.rms_f16(x, w, 1e-6, out)
    ref = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w).half()
    assert torch.allclose(out.float(), ref.float(), atol=2e-3, rtol=2e-3)
    a = torch.randn(7, 12288, generator=g, device=DEV).half()
    b = torch.randn(7, 12288, generator=g, device=DEV).half()
    ref = (torch.nn.functional.silu(a.float()) * b.float()).half()
    ops.silu_mul_f16(a, b)
    assert torch.allclose(a.float(), ref.float(), atol=2e-3, rtol=2e-3)
