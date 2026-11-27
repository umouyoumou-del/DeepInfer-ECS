"""CPU tests of the plain-PyTorch Ling-3.0 reference (tiny random configs; no accelerator needed)."""

from __future__ import annotations

import pytest
import torch

from deepinfer.ling3.config import Ling3Config
from deepinfer.ling3.int4 import dequant_int4, pack_int4, quantize_int4, unpack_int4
from deepinfer.ling3.kda import kda_chunk, kda_gate, kda_recurrent, l2norm, short_conv
from deepinfer.ling3.reference import Ling3Cache, Ling3Reference, route


def tiny_config(**kw) -> Ling3Config:
    d = dict(vocab_size=97, hidden_size=64, num_hidden_layers=6, num_attention_heads=2, head_dim=32,
             intermediate_size=96, moe_intermediate_size=32, moe_shared_expert_intermediate_size=32,
             num_experts=16, num_experts_per_tok=4, n_group=4, topk_group=2, routed_scaling_factor=2.5,
             first_k_dense_replace=1, layer_group_size=3, kv_lora_rank=32, qk_nope_head_dim=16,
             qk_rope_head_dim=8, v_head_dim=16, rope_theta=10000.0, num_nextn_predict_layers=1,
             # loose clamps like the real model (4 / 7): a tight limit would sit inside the activation
             # distribution, where the clamp's gradient is discontinuous
             expert_swiglu_limit_list=[0, 0, 0, 0, 4.0, 4.0], share_expert_swiglu_limit_list=[0, 0, 0, 0, 0, 7.0])
    d.update(kw)
    return Ling3Config(**d)


def tiny_checkpoint(cfg: Ling3Config, seed: int = 0, int4: bool = False) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    D, H = cfg.hidden_size, cfg.num_attention_heads
    t: dict[str, torch.Tensor] = {}

    def rnd(*shape, s=None):
        s = (shape[-1] ** -0.5) if s is None else s
        return (torch.randn(*shape, generator=g) * s).to(torch.bfloat16)

    t["model.word_embeddings.weight"] = rnd(cfg.vocab_size, D, s=1.0)
    t["lm_head.weight"] = rnd(cfg.vocab_size, D)
    t["model.norm.weight"] = (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)
    for i in range(cfg.num_hidden_layers + cfg.num_nextn_predict_layers):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)
        t[p + "post_attention_layernorm.weight"] = (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)
        a = p + "attention."
        if cfg.is_mla(i):
            t[a + "q_proj.weight"] = rnd(H * cfg.qk_head_dim, D)
            t[a + "kv_a_proj_with_mqa.weight"] = rnd(cfg.kv_lora_rank + cfg.qk_rope_head_dim, D)
            t[a + "kv_a_layernorm.weight"] = (1 + 0.1 * torch.randn(cfg.kv_lora_rank, generator=g)).to(torch.bfloat16)
            t[a + "kv_b_proj.weight"] = rnd(H * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank)
            t[a + "g_proj.weight"] = rnd(H, D)
            t[a + "dense.weight"] = rnd(D, H * cfg.v_head_dim)
        else:
            P = H * cfg.head_dim
            for n in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
                t[a + n + ".weight"] = rnd(P, D)
            for n in ("q_conv1d", "k_conv1d", "v_conv1d"):
                t[a + n + ".weight"] = rnd(P, 1, cfg.short_conv_kernel_size, s=0.5)
            t[a + "b_proj.weight"] = rnd(H, D)
            t[a + "A_log"] = torch.log(torch.empty(H).uniform_(1, 16, generator=g))
            t[a + "dt_bias"] = torch.randn(P, generator=g) * 0.5
            t[a + "o_norm.weight"] = (1 + 0.1 * torch.randn(cfg.head_dim, generator=g)).to(torch.bfloat16)
            t[a + "o_proj.weight"] = rnd(D, P)
        m = p + "mlp."
        if cfg.is_moe(i):
            t[m + "gate.weight"] = torch.randn(cfg.num_experts, D, generator=g) * D ** -0.5
            t[m + "gate.expert_bias"] = torch.randn(cfg.num_experts, generator=g) * 0.05
            for e in range(cfg.num_experts):
                for n, shp in (("gate_proj", (cfg.moe_intermediate_size, D)), ("up_proj", (cfg.moe_intermediate_size, D)),
                               ("down_proj", (D, cfg.moe_intermediate_size))):
                    w = rnd(*shp)
                    base = m + f"experts.{e}.{n}"
                    if int4:
                        pk, sc = quantize_int4(w, cfg.int4_group_size if cfg.is_int4 else 32)
                        t[base + ".weight_packed"], t[base + ".weight_scale"] = pk, sc
                        t[base + ".weight_shape"] = torch.tensor(shp)
                    else:
                        t[base + ".weight"] = w
            S = cfg.moe_shared_expert_intermediate_size
            t[m + "shared_experts.gate_proj.weight"] = rnd(S, D)
            t[m + "shared_experts.up_proj.weight"] = rnd(S, D)
            t[m + "shared_experts.down_proj.weight"] = rnd(D, S)
        else:
            t[m + "gate_proj.weight"] = rnd(cfg.intermediate_size, D)
            t[m + "up_proj.weight"] = rnd(cfg.intermediate_size, D)
            t[m + "down_proj.weight"] = rnd(D, cfg.intermediate_size)
        if i >= cfg.num_hidden_layers:
            for n in ("enorm", "hnorm", "final_layernorm"):
                t[p + n + ".weight"] = (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)
            t[p + "eh_proj.weight"] = rnd(D, 2 * D)
    return t


INT4_QCFG = {"quant_method": "compressed-tensors", "format": "pack-quantized",
             "config_groups": {"group_0": {"weights": {"num_bits": 4, "symmetric": True, "group_size": 32}}}}


# --------------------------------------------------------------------------------------------------- KDA
def _kda_inputs(B=2, T=37, H=2, K=32, V=24, seed=0, grad=False):
    g = torch.Generator().manual_seed(seed)
    q = l2norm(torch.randn(B, T, H, K, generator=g))
    k = l2norm(torch.randn(B, T, H, K, generator=g))
    v = torch.randn(B, T, H, V, generator=g)
    f = torch.randn(B, T, H, K, generator=g)
    A_log = torch.log(torch.empty(H).uniform_(1, 16, generator=g))
    dt = torch.randn(H * K, generator=g) * 0.5
    gate = kda_gate(f, A_log, dt, -5.0)
    beta = torch.rand(B, T, H, generator=g)
    s0 = torch.randn(B, H, K, V, generator=g) * 0.1
    ts = [q, k, v, gate, beta, s0]
    if grad:
        for x in ts:
            x.requires_grad_(True)
    return ts


@pytest.mark.parametrize("T", [1, 16, 37, 64])
def test_kda_chunk_matches_recurrent(T):
    q, k, v, g, beta, s0 = _kda_inputs(T=T)
    o1, s1 = kda_recurrent(q, k, v, g, beta, state=s0)
    o2, s2 = kda_chunk(q, k, v, g, beta, state=s0, chunk=16)
    torch.testing.assert_close(o2, o1, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s2, s1, rtol=1e-4, atol=1e-4)


def test_kda_chunk_gradients_match_recurrent():
    ts = _kda_inputs(B=1, T=40, grad=True)
    w = torch.randn(1, 40, 2, 24)
    (kda_recurrent(*ts[:5], state=ts[5])[0] * w).sum().backward()
    ref = [x.grad.clone() for x in ts]
    for x in ts:
        x.grad = None
    (kda_chunk(*ts[:5], state=ts[5], chunk=16)[0] * w).sum().backward()
    for a, b in zip([x.grad for x in ts], ref):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)


def test_kda_state_continuation():
    q, k, v, g, beta, s0 = _kda_inputs(T=50)
    o_all, s_all = kda_chunk(q, k, v, g, beta, state=s0)
    o_a, s_a = kda_chunk(q[:, :23], k[:, :23], v[:, :23], g[:, :23], beta[:, :23], state=s0)
    o_b, s_b = kda_recurrent(q[:, 23:], k[:, 23:], v[:, 23:], g[:, 23:], beta[:, 23:], state=s_a)
    torch.testing.assert_close(torch.cat([o_a, o_b], 1), o_all, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s_b, s_all, rtol=1e-4, atol=1e-4)


def test_short_conv_streaming():
    g = torch.Generator().manual_seed(3)
    x, w = torch.randn(2, 11, 8, generator=g), torch.randn(8, 1, 4, generator=g)
    y_all, st_all = short_conv(x, w)
    y_a, st = short_conv(x[:, :5], w)
    ys = [y_a]
    for t in range(5, 11):
        y_t, st = short_conv(x[:, t:t + 1], w, st)
        ys.append(y_t)
    torch.testing.assert_close(torch.cat(ys, 1), y_all, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(st, st_all)
    ref = torch.nn.functional.conv1d(x.transpose(1, 2), w, padding=3, groups=8)[..., :11]
    torch.testing.assert_close(y_all, torch.nn.functional.silu(ref).transpose(1, 2), rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------------------------------- int4
def test_int4_pack_roundtrip_and_layout():
    g = torch.Generator().manual_seed(1)
    q = torch.randint(-8, 8, (5, 64), generator=g, dtype=torch.int8)
    pk = pack_int4(q)
    assert pk.dtype == torch.int32 and pk.shape == (5, 8)
    torch.testing.assert_close(unpack_int4(pk), q)
    # element 8j+i of a row lives in bits 4i..4i+3 of word j with a +8 offset
    word = int(pk[0, 0]) & 0xFFFFFFFF
    assert [((word >> (4 * i)) & 0xF) - 8 for i in range(8)] == q[0, :8].tolist()


def test_int4_matches_compressed_tensors_if_available():
    ct = pytest.importorskip("compressed_tensors.compressors.quantized_compressors.pack_quantized")
    g = torch.Generator().manual_seed(2)
    q = torch.randint(-8, 8, (4, 32), generator=g, dtype=torch.int8)
    torch.testing.assert_close(pack_int4(q), ct.pack_to_int32(q, 4))
    torch.testing.assert_close(ct.unpack_from_int32(pack_int4(q), 4, torch.Size([4, 32])), q)


def test_int4_quantize_error_bound():
    g = torch.Generator().manual_seed(4)
    w = torch.randn(16, 128, generator=g)
    pk, sc = quantize_int4(w, 32)
    wd = dequant_int4(pk, sc, 32, torch.float32)
    step = sc.float().repeat_interleave(32, -1)
    ratio = float(((wd - w).abs() / step).max())
    assert ratio <= 0.5 + 7.5 * 2 ** -8, ratio            # +amax may clip 8 -> 7 after bf16 scale rounding


# --------------------------------------------------------------------------------------------------- model
def _model(cfg, ckpt, dtype=torch.float32):
    return Ling3Reference(cfg, ckpt.__getitem__, "cpu", dtype)


def test_layer_layout_matches_ling3_flash():
    cfg = Ling3Config()
    assert cfg.mla_layers == [5, 11, 17, 23, 29, 35, 41]
    assert len(cfg.kda_layers) == 35 and cfg.is_mla(42) and cfg.is_moe(42) and not cfg.is_moe(1)


def test_routing_group_limit():
    cfg = tiny_config()
    g = torch.Generator().manual_seed(5)
    h, gw, b = torch.randn(9, 64, generator=g), torch.randn(16, 64, generator=g), torch.zeros(16)
    idx, w = route(h, gw, b, cfg)
    groups = idx // (cfg.num_experts // cfg.n_group)
    assert all(len(set(r.tolist())) <= cfg.topk_group for r in groups)
    torch.testing.assert_close(w.sum(-1), torch.full((9,), cfg.routed_scaling_factor))


def test_prefill_equals_incremental_decode():
    cfg = tiny_config()
    m = _model(cfg, tiny_checkpoint(cfg))
    ids = torch.randint(0, cfg.vocab_size, (2, 21), generator=torch.Generator().manual_seed(7))
    full, _, _ = m.forward(ids)
    cache = Ling3Cache()
    part, _, cache = m.forward(ids[:, :9], cache)
    steps = [part]
    for t in range(9, 21):
        lg, _, cache = m.forward(ids[:, t:t + 1], cache)
        steps.append(lg)
    torch.testing.assert_close(torch.cat(steps, 1), full, rtol=2e-4, atol=2e-4)


def test_chunked_and_recurrent_model_agree():
    cfg = tiny_config()
    m = _model(cfg, tiny_checkpoint(cfg))
    ids = torch.randint(0, cfg.vocab_size, (1, 33), generator=torch.Generator().manual_seed(8))
    a, _, _ = m.forward(ids, chunked=True)
    b, _, _ = m.forward(ids, chunked=False)
    torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4)


def test_int4_checkpoint_equals_dequantised_bf16():
    cfg4 = tiny_config(quantization_config=INT4_QCFG)
    ck4 = tiny_checkpoint(cfg4, int4=True)
    ck16 = {k: v for k, v in ck4.items() if ".experts." not in k}
    for k in [k for k in ck4 if k.endswith(".weight_packed")]:
        base = k[: -len(".weight_packed")]
        ck16[base + ".weight"] = dequant_int4(ck4[k], ck4[base + ".weight_scale"], 32, torch.float32)
    cfg16 = tiny_config()
    ids = torch.randint(0, cfg4.vocab_size, (1, 12), generator=torch.Generator().manual_seed(9))
    a, _, _ = _model(cfg4, ck4).forward(ids)
    b, _, _ = _model(cfg16, ck16).forward(ids)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_mtp_head_runs():
    cfg = tiny_config()
    m = _model(cfg, tiny_checkpoint(cfg))
    ids = torch.randint(0, cfg.vocab_size, (1, 10), generator=torch.Generator().manual_seed(10))
    logits, hidden, cache = m.forward(ids)
    nxt = logits.argmax(-1)
    mtp = m.mtp(hidden, nxt, Ling3Cache(), 0)
    assert mtp.shape == logits.shape and torch.isfinite(mtp).all()


def test_causal_attention_manual_matches_sdpa():
    from deepinfer.ling3.attn import causal_attention
    g = torch.Generator().manual_seed(12)
    q = torch.randn(1, 3, 20, 24, generator=g)
    k = torch.randn(1, 3, 33, 24, generator=g)
    v = torch.randn(1, 3, 33, 16, generator=g)
    for T in (20, 33):
        qq, kk, vv = q[:, :, :T] if T == 20 else torch.randn(1, 3, 33, 24, generator=g), k, v
        ref = causal_attention(qq, kk, vv, 0.2, use_sdpa=True)
        man = causal_attention(qq, kk, vv, 0.2, chunk=7, use_sdpa=False)
        torch.testing.assert_close(man, ref, rtol=1e-5, atol=1e-5)


def test_grouped_moe_matches_per_expert_loop():
    from deepinfer.ling3.int4 import quantize_int4
    from deepinfer.ling3.moe import grouped_moe
    from deepinfer.ling3.reference import swiglu
    cfg = tiny_config(quantization_config=INT4_QCFG)
    g = torch.Generator().manual_seed(41)
    E, D, Fi = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
    gu = torch.randn(E, 2 * Fi, D, generator=g) * D ** -0.5
    dn = torch.randn(E, D, Fi, generator=g) * Fi ** -0.5
    x = torch.randn(11, D, generator=g).to(torch.bfloat16)
    idx = torch.stack([torch.randperm(E, generator=g)[:cfg.num_experts_per_tok] for _ in range(11)])
    wts = torch.rand(11, cfg.num_experts_per_tok, generator=g)
    r = 2
    elora = {n: torch.randn(E, *s, generator=g) * 0.05 for n, s in
             (("ag", (r, D)), ("bg", (Fi, r)), ("au", (r, D)), ("bu", (Fi, r)), ("ad", (r, Fi)), ("bd", (D, r)))}
    for limit, el, scale in ((None, None, 1.0), (0.5, elora, 0.25)):
        ref = torch.zeros(11, D, dtype=torch.float32)
        for t in range(11):
            for j in range(idx.shape[1]):
                e = int(idx[t, j])
                gw, uw = gu[e, :Fi], gu[e, Fi:]
                dw = dn[e]
                if el is not None:
                    gw = gw + scale * el["bg"][e] @ el["ag"][e]
                    uw = uw + scale * el["bu"][e] @ el["au"][e]
                    dw = dw + scale * el["bd"][e] @ el["ad"][e]
                ref[t] += float(wts[t, j]) * swiglu(x[t:t + 1], gw, uw, dw, limit)[0].float()
        qgu, sgu = quantize_int4(gu, 32)
        qdn, sdn = quantize_int4(dn, 32)
        from deepinfer.ling3.int4 import dequant_int4
        got = grouped_moe(x, idx, wts, lambda e: (dequant_int4(qgu[e], sgu[e], 32), dequant_int4(qdn[e], sdn[e], 32)),
                          E, Fi, limit, el, scale, group_experts=5)
        # the reference uses the same (quantised) weights, so only bf16 accumulation order differs
        ref2 = torch.zeros(11, D, dtype=torch.float32)
        gu_q, dn_q = dequant_int4(qgu, sgu, 32, torch.float32), dequant_int4(qdn, sdn, 32, torch.float32)
        for t in range(11):
            for j in range(idx.shape[1]):
                e = int(idx[t, j])
                gw, uw, dw = gu_q[e, :Fi], gu_q[e, Fi:], dn_q[e]
                if el is not None:
                    gw = gw + scale * el["bg"][e] @ el["ag"][e]
                    uw = uw + scale * el["bu"][e] @ el["au"][e]
                    dw = dw + scale * el["bd"][e] @ el["ad"][e]
                ref2[t] += float(wts[t, j]) * swiglu(x[t:t + 1].float(), gw, uw, dw, limit)[0]
        assert float((got - ref2).norm() / ref2.norm()) < 2e-2
