"""Unit tests for 9B-A1.5B Sandwich Loop MoE + Hybrid KV architecture prototype."""

from __future__ import annotations

import torch

from deepinfer.moe.loop_moe import LoopMoEConfig, LoopMoEModel


def test_loop_moe_9b_a15b_budget() -> None:
    cfg = LoopMoEConfig()
    b1 = cfg.param_budget(loops=1)
    b4 = cfg.param_budget(loops=4)
    assert 8.0 <= b1["total_params_b"] <= 9.5
    assert 1.1 <= b1["active_params_b"] <= 1.6
    assert b1["q4km_total_gb"] < 5.6  # fits 100% inside NVIDIA A2 free VRAM
    assert b1["effective_layers"] == 16.0
    assert b4["effective_layers"] == 52.0
    assert b4["active_params_b"] > 3.0


def test_loop_moe_forward_dynamic_routing_and_last_loop_kv() -> None:
    tiny = LoopMoEConfig(
        hidden_size=64,
        vocab_size=256,
        prelude_layers=1,
        core_layers=4,
        coda_layers=1,
        num_heads=4,
        num_kv_heads=2,
        full_attn_every=2,
        num_routed_experts=8,
        top_k=2,
        expert_ff=32,
        shared_ff=32,
        max_loops=3,
        halt_threshold=0.5,
    )
    torch.manual_seed(7)
    model = LoopMoEModel(tiny).eval()

    # Prefill 4 tokens with R=3 loops
    x_pre = torch.randint(0, tiny.vocab_size, (1, 4))
    with torch.no_grad():
        logits, info = model(x_pre, loops=3)
    assert logits.shape == (1, 4, tiny.vocab_size)
    assert info["executed_loops"] == 3
    assert info["effective_layers"] == 1 + 4 * 3 + 1

    # Verify Last-Loop KV invariance: Full-Attn core KV cache has seq_len == 4 (NOT 4 * 3 = 12!)
    cache = info["cache"]
    for idx, layer in enumerate(model.core):
        if layer.is_full_attn:
            k_cached, _ = cache["core"][idx]
            assert k_cached.shape[2] == 4, f"KV bloated across loops: {k_cached.shape}"

    # Verify 1-token decode step grows Full-Attn KV by exactly 1 even with R=3 loops
    x_dec = torch.randint(0, tiny.vocab_size, (1, 1))
    with torch.no_grad():
        logits2, info2 = model(x_dec, loops=3, cache=cache)
    assert logits2.shape == (1, 1, tiny.vocab_size)
    for idx, layer in enumerate(model.core):
        if layer.is_full_attn:
            k_cached, _ = info2["cache"]["core"][idx]
            assert k_cached.shape[2] == 5

    # Verify Adaptive Early-Exit fires when halt_gate bias is high
    with torch.no_grad():
        model.halt_gate.bias.fill_(5.0)
        _, info_early = model(x_dec, loops=3, adaptive=True)
    assert info_early["executed_loops"] == 1
