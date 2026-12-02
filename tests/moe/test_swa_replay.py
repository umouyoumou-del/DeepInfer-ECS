"""Tests for SWA Bounded Suffix Replay (YOCO prefill truncation) via init.ae & LoopMoEModel."""

from __future__ import annotations

import os

import pytest
import torch

from deepinfer.moe import aether_ctrl
from deepinfer.moe.loop_moe import LoopMoEConfig, LoopMoEModel
from deepinfer.moe.swa_replay import SWAReplayConfig, compute_replay_window, slice_prefill_suffix


@pytest.mark.skipif(not aether_ctrl.available(), reason="libaura_ctrl.so not built")
def test_swa_replay_window_in_init_ae() -> None:
    assert aether_ctrl.swa_replay_window(4096, keep_tokens=140, compact=True) == 140
    assert aether_ctrl.swa_replay_window(64, keep_tokens=140, compact=True) == 64
    assert aether_ctrl.swa_replay_window(4096, keep_tokens=140, compact=False) == 4096


def test_slice_prefill_suffix_and_env_config(monkeypatch) -> None:
    monkeypatch.setenv("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "compact")
    monkeypatch.setenv("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "140")
    cfg = SWAReplayConfig.from_env()
    assert cfg.compact is True
    assert cfg.keep_tokens == 140

    h = torch.randn(1, 512, 64)
    sliced, dropped = slice_prefill_suffix(h, keep_tokens=cfg.keep_tokens, compact=cfg.compact)
    assert sliced.shape == (1, 140, 64)
    assert dropped == 372
    assert torch.equal(sliced, h[:, -140:, :])


def test_loop_moe_yoco_bounded_coda_replay() -> None:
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
        max_loops=2,
    )
    model = LoopMoEModel(tiny).eval()
    x = torch.randint(0, 64, (1, 200))
    with torch.no_grad():
        logits, info = model(x, loops=1, yoco_keep_tokens=32)
    assert logits.shape == (1, 32, 64)
    assert info["yoco_dropped_prefix"] == 168
