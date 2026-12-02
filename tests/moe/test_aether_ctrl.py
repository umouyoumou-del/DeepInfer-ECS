"""End-to-end tests verifying DeepInfer-ECS CPU control plane executes init.ae via libaura_ctrl.so."""

from __future__ import annotations

import pytest
import torch

from deepinfer.moe import aether_ctrl
from deepinfer.moe.cpu_ngram_drafter import CPUNgramDrafter, match_prefix
from deepinfer.moe.loop_moe import LoopMoEConfig, LoopMoEModel


@pytest.mark.skipif(not aether_ctrl.available(), reason="libaura_ctrl.so not built")
def test_aether_ctrl_init_ae_symbols_and_parity() -> None:
    assert "init.ae" in aether_ctrl.version()
    hist = [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30]
    assert aether_ctrl.ngram_propose(hist, 4) == [40, 50, 60, 70]
    assert aether_ctrl.match_prefix([40, 50, 60], [40, 50, 99, 70]) == 2
    assert aether_ctrl.should_halt(0.90, 0, 4, 0.85) is True
    assert aether_ctrl.should_halt(0.40, 0, 4, 0.85) is False
    assert aether_ctrl.should_halt(0.10, 3, 4, 0.85) is True
    assert aether_ctrl.plan_spec_k(50, 32, 0.85, True) == 32
    assert aether_ctrl.plan_spec_k(50, 32, 0.10, True) == 4
    assert aether_ctrl.plan_spec_k(50, 32, 0.90, False) == 0


@pytest.mark.skipif(not aether_ctrl.available(), reason="libaura_ctrl.so not built")
def test_drafter_and_loop_moe_delegate_to_init_ae() -> None:
    drafter = CPUNgramDrafter(n_min=2, n_max=5)
    drafter.ingest([10, 20, 30, 40, 50, 60, 10, 20, 30])
    assert drafter.backend == "aether:init.ae"
    assert drafter.propose(3) == [40, 50, 60]
    assert match_prefix([40, 50, 60], [40, 50, 60, 99]) == 3

    tiny = LoopMoEConfig(
        hidden_size=32,
        vocab_size=64,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        num_heads=2,
        num_kv_heads=1,
        full_attn_every=2,
        num_routed_experts=4,
        top_k=2,
        expert_ff=16,
        shared_ff=16,
        max_loops=3,
        halt_threshold=0.8,
    )
    model = LoopMoEModel(tiny).eval()
    with torch.no_grad():
        model.halt_gate.bias.fill_(5.0)
        _, info = model(torch.randint(0, 64, (1, 2)), loops=3, adaptive=True)
    assert info["executed_loops"] == 1
