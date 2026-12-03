"""End-to-end tests for AURA v2.1.0 MimiCat V1 / Ling-3.0 INT4 MoE, Streaming LoRA & Hybrid Offload."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from deepinfer.ling3.config import Ling3Config
from deepinfer.ling3.int4 import dequant_int4, quantize_int4
from deepinfer.ling3.lora_train import ExpertLoRA, ExpertStore, Ling3LoRATrainer, LoRAConfig
from deepinfer.ling3.moe import grouped_moe
from deepinfer.ling3.runtime import Ling3Runtime, SamplingParams
from deepinfer.moe import aether_ctrl, aura_backend


def _tiny_int4_cfg() -> Ling3Config:
    return Ling3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        num_nextn_predict_layers=0,
        first_k_dense_replace=1,
        num_attention_heads=4,
        head_dim=16,
        kv_lora_rank=32,
        q_lora_rank=None,
        qk_nope_head_dim=12,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=8,
        num_shared_experts=1,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=1.5,
        layer_group_size=2,
        expert_swiglu_limit_list=[None, None, 0.85, 0.65],
        share_expert_swiglu_limit_list=[None, None, 1.0, 1.0],
        quantization_config={
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 32, "symmetric": True}}},
        },
    )


def _tiny_int4_ckpt(cfg: Ling3Config, seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    s = 0.04
    ck: dict[str, torch.Tensor] = {}
    D = cfg.hidden_size
    ck["model.word_embeddings.weight"] = (torch.randn(cfg.vocab_size, D, generator=g) * s).bfloat16()
    ck["model.norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    ck["lm_head.weight"] = (torch.randn(cfg.vocab_size, D, generator=g) * s).bfloat16()

    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        ck[p + "input_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        ck[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        ap = p + "attention."
        if cfg.is_mla(i):
            H = cfg.num_attention_heads
            ck[ap + "q_proj.weight"] = (torch.randn(H * cfg.qk_head_dim, D, generator=g) * s).bfloat16()
            ck[ap + "kv_a_proj_with_mqa.weight"] = (torch.randn(cfg.kv_lora_rank + cfg.qk_rope_head_dim, D, generator=g) * s).bfloat16()
            ck[ap + "kv_a_layernorm.weight"] = torch.ones(cfg.kv_lora_rank, dtype=torch.bfloat16)
            ck[ap + "kv_b_proj.weight"] = (torch.randn(H * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank, generator=g) * s).bfloat16()
            ck[ap + "g_proj.weight"] = (torch.randn(H, D, generator=g) * s).bfloat16()
            ck[ap + "dense.weight"] = (torch.randn(D, H * cfg.v_head_dim, generator=g) * s).bfloat16()
        else:
            H, hd = cfg.num_attention_heads, cfg.head_dim
            P = H * hd
            for n in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
                ck[ap + f"{n}.weight"] = (torch.randn(P, D, generator=g) * s).bfloat16()
            ck[ap + "b_proj.weight"] = (torch.randn(H, D, generator=g) * s).bfloat16()
            for n in ("q_conv1d", "k_conv1d", "v_conv1d"):
                ck[ap + f"{n}.weight"] = (torch.randn(P, 1, cfg.short_conv_kernel_size, generator=g) * s).bfloat16()
            ck[ap + "A_log"] = torch.zeros(H, dtype=torch.float32)
            ck[ap + "dt_bias"] = torch.zeros(P, dtype=torch.float32)
            ck[ap + "o_norm.weight"] = torch.ones(hd, dtype=torch.float32)
            ck[ap + "o_proj.weight"] = (torch.randn(D, P, generator=g) * s).bfloat16()

        mp = p + "mlp."
        if cfg.is_moe(i):
            ck[mp + "gate.weight"] = (torch.randn(cfg.num_experts, D, generator=g) * s).bfloat16()
            ck[mp + "gate.expert_bias"] = torch.zeros(cfg.num_experts, dtype=torch.float32)
            S = cfg.moe_shared_expert_intermediate_size
            ck[mp + "shared_experts.gate_proj.weight"] = (torch.randn(S, D, generator=g) * s).bfloat16()
            ck[mp + "shared_experts.up_proj.weight"] = (torch.randn(S, D, generator=g) * s).bfloat16()
            ck[mp + "shared_experts.down_proj.weight"] = (torch.randn(D, S, generator=g) * s).bfloat16()
            Fi = cfg.moe_intermediate_size
            for e in range(cfg.num_experts):
                for proj, shape in (("gate_proj", (Fi, D)), ("up_proj", (Fi, D)), ("down_proj", (D, Fi))):
                    w = torch.randn(*shape, generator=g) * s
                    qp, qs = quantize_int4(w, group=cfg.int4_group_size)
                    ck[mp + f"experts.{e}.{proj}.weight_packed"] = qp
                    ck[mp + f"experts.{e}.{proj}.weight_scale"] = qs
        else:
            Fi = cfg.intermediate_size
            ck[mp + "gate_proj.weight"] = (torch.randn(Fi, D, generator=g) * s).bfloat16()
            ck[mp + "up_proj.weight"] = (torch.randn(Fi, D, generator=g) * s).bfloat16()
            ck[mp + "down_proj.weight"] = (torch.randn(D, Fi, generator=g) * s).bfloat16()
    return ck


@pytest.mark.skipif(not aether_ctrl.available(), reason="libaura_ctrl.so unavailable")
def test_init_ae_v21_ling3_and_lora_rules() -> None:
    assert aether_ctrl.version() >= "2.1.0-init.ae"
    assert aether_ctrl.ling3_prefer_host_moe(1, layer_bytes_mb=1433, pcie_gbps=16.0, cpu_threads=8) is True
    assert aether_ctrl.ling3_prefer_host_moe(4096, layer_bytes_mb=1433, pcie_gbps=32.0, cpu_threads=2) is False
    c = aether_ctrl.lora_stream_chunk_tokens(8192, vram_free_mb=4096, hidden_size=2048)
    assert 128 <= c <= 4096 and (c % 64 == 0)


@pytest.mark.skipif(not aura_backend.has_ling3_int4(), reason="AURA v2.1.0 INT4 kernels unavailable")
@pytest.mark.parametrize("limit", [None, 0.45])
def test_ling3_int4_linear_and_moe_autograd_parity(limit: float | None) -> None:
    g = torch.Generator().manual_seed(42)
    E, D, F, T, K = 8, 64, 96, 11, 2
    w_raw = torch.randn(48, D, generator=g) * 0.1
    wp, ws = quantize_int4(w_raw, group=32)
    w_ref = dequant_int4(wp, ws, 32, dtype=torch.float32)

    w_aura = aura_backend.dequant_pack_int4(wp, ws, group_size=32, dtype=torch.float32)
    torch.testing.assert_close(w_aura, w_ref, rtol=1e-6, atol=1e-6)

    x_lin = torch.randn(5, D, generator=g, dtype=torch.bfloat16)
    y_lin = aura_backend.ling3_int4_linear(x_lin, wp, ws, group_size=32, trans_w=False)
    assert y_lin.dtype == torch.bfloat16
    torch.testing.assert_close(y_lin.float(), (x_lin.float() @ w_ref.T).bfloat16().float(), rtol=1e-2, atol=1e-2)

    dy_lin = torch.randn(5, 48, generator=g, dtype=torch.float32)
    dx_lin = aura_backend.ling3_int4_linear(dy_lin, wp, ws, group_size=32, trans_w=True)
    torch.testing.assert_close(dx_lin, dy_lin @ w_ref, rtol=1e-5, atol=1e-5)

    gu_q, gu_s, d_q, d_s = [], [], [], []
    for _ in range(E):
        gq, gs = quantize_int4(torch.randn(2 * F, D, generator=g) * 0.12, group=32)
        dq, ds = quantize_int4(torch.randn(D, F, generator=g) * 0.12, group=32)
        gu_q.append(gq); gu_s.append(gs); d_q.append(dq); d_s.append(ds)
    gu_q_t, gu_s_t = torch.stack(gu_q), torch.stack(gu_s)
    d_q_t, d_s_t = torch.stack(d_q), torch.stack(d_s)

    idx = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).to(torch.int64)
    wts0 = torch.rand(T, K, generator=g, dtype=torch.float32)
    wts0 = wts0 / wts0.sum(dim=-1, keepdim=True)
    x0 = torch.randn(T, D, generator=g, dtype=torch.float32)
    upstream = torch.randn(T, D, generator=g, dtype=torch.float32)

    # Reference autograd
    x_ref = x0.clone().requires_grad_(True)
    w_ref_t = wts0.clone().requires_grad_(True)
    w_gu_f = dequant_int4(gu_q_t, gu_s_t, 32, torch.float32)
    w_d_f = dequant_int4(d_q_t, d_s_t, 32, torch.float32)
    y_ref = grouped_moe(
        x_ref, idx, w_ref_t,
        lambda sel: (w_gu_f.index_select(0, sel), w_d_f.index_select(0, sel)),
        E, F, limit=limit,
    )
    (y_ref * upstream).sum().backward()

    # AURA v2.1 autograd (zero BF16/FP32 weight materialization)
    x_aura = x0.clone().requires_grad_(True)
    w_aura_t = wts0.clone().requires_grad_(True)
    y_aura = aura_backend.ling3_int4_moe_autograd(
        x_aura, idx, w_aura_t, gu_q_t, gu_s_t, d_q_t, d_s_t,
        group_size=32, swiglu_limit=limit,
    )
    (y_aura * upstream).sum().backward()

    torch.testing.assert_close(y_aura, y_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(x_aura.grad, x_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w_aura_t.grad, w_ref_t.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not aura_backend.has_ling3_int4(), reason="AURA v2.1.0 INT4 kernels unavailable")
def test_mimicat_v1_runtime_and_zero_dequant_streaming_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _tiny_int4_cfg()
    ck = _tiny_int4_ckpt(cfg, seed=19)

    # 1. Runtime end-to-end generation on INT4 host bank via AURA
    rt = Ling3Runtime("", device="cpu", dtype=torch.float32, getter=ck.__getitem__, cfg=cfg, log=None, fast=False)
    out_toks, stats = rt.generate([1, 5, 9, 13, 17, 21, 25, 29, 33], SamplingParams(temperature=0.0), max_new_tokens=4)
    assert len(out_toks) == 4 and stats.completion_tokens == 4

    # 2. Streaming LoRA trainer (expert_rank=0 + Sandwich Loop, matching train_mimicat_v1_loop_cot.py)
    #    Verify ExpertStore.dequant is NEVER called because AURA executes INT4 forward + backward in-situ!
    store = ExpertStore(cfg, "cpu", pin=False)
    for i in range(cfg.num_hidden_layers):
        if cfg.is_moe(i):
            store.add_layer(i, ck.__getitem__)

    dequant_calls = 0
    orig_dequant = store.dequant

    def _spy_dequant(*args, **kwargs):
        nonlocal dequant_calls
        dequant_calls += 1
        return orig_dequant(*args, **kwargs)

    monkeypatch.setattr(store, "dequant", _spy_dequant)

    lcfg = LoRAConfig(
        rank=4, alpha=8.0, expert_rank=0, train_mtp=False, mtp_weight=0.0,
        first_trained_layer=1, loop_start=1, loop_end=3, loop_max_r=2,
    )
    tr = Ling3LoRATrainer(cfg, ck.__getitem__, store, lcfg, device="cpu", dtype=torch.float32, seed=5, test_std_b=0.05)
    ids = torch.tensor([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], dtype=torch.long)
    labels = ids.clone()
    labels[:3] = -100
    docs = [(0, 6), (6, 12)]

    m0 = tr.forward_backward(ids, labels, docs)
    tr.optimizer_step(lr=5e-3)
    m1 = tr.forward_backward(ids, labels, docs)
    assert dequant_calls == 0, f"Expected 0 dequant calls with AURA host INT4 MoE, got {dequant_calls}"
    assert m1["loss"] < m0["loss"]

    # 3. Verify bind_linear preserves input dtype on Q8_0 (hybrid offload path)
    lin = nn.Linear(64, 32, bias=False)
    w_f32 = torch.randn(32, 64, dtype=torch.float32) * 0.1
    packed_q8 = aura_backend.quantize_q8_0(w_f32)
    aura_backend.bind_linear(lin, packed_q8, "Q8_0", out_features=32, in_features=64)
    x_fp16 = torch.randn(2, 3, 64, dtype=torch.float16)
    y_fp16 = lin(x_fp16)
    assert y_fp16.shape == (2, 3, 32) and y_fp16.dtype == torch.float16
