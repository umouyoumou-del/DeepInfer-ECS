"""Tests for DeepSeek-DeepInfer inspired ports: DSpark varlen k (init.ae), EPLBTracker, Platform."""

from __future__ import annotations

import pytest
import torch

from deepinfer.ling3.eplb_tracker import EPLBTracker
from deepinfer.moe import aether_ctrl
from deepinfer.moe.platform import current_platform


@pytest.mark.skipif(not aether_ctrl.available(), reason="libaura_ctrl.so not built")
def test_dspark_varlen_k_in_init_ae() -> None:
    # High-confidence draft keeps full k
    assert aether_ctrl.dspark_varlen_k([0.95, 0.92, 0.90, 0.88, 0.85], max_k=5) == 5
    # Low-confidence tail is truncated early to avoid wasted GPU MoE expert activations
    assert aether_ctrl.dspark_varlen_k([0.92, 0.85, 0.30, 0.90, 0.90], max_k=5) == 2
    # Cumulative confidence decay truncates before min_cum_conf=0.25
    # 0.65 * 0.65 = 0.4225, * 0.65 = 0.2746, * 0.65 = 0.1785 (< 0.25) -> k = 3
    assert aether_ctrl.dspark_varlen_k([0.65, 0.65, 0.65, 0.65, 0.65], max_k=5) == 3
    # Immediate low confidence -> k = 0 (skip verification)
    assert aether_ctrl.dspark_varlen_k([0.20, 0.95], max_k=5) == 0


def test_eplb_tracker_beats_static_subset_on_skewed_moe() -> None:
    num_layers, num_experts, k_sub = 4, 512, 64
    tracker = EPLBTracker(num_layers=num_layers, num_experts=num_experts, ema_decay=0.8)
    # Simulate realistic Zipfian MoE routing concentrated on experts 200..263
    g = torch.Generator().manual_seed(42)
    hot_pool = torch.arange(200, 264)
    for _ in range(10):
        idx = hot_pool[torch.randint(0, len(hot_pool), (32, 8), generator=g)]
        wts = torch.full((32, 8), 0.125)
        tracker.observe(0, idx, wts)

    static_cov = tracker.coverage(0, list(range(k_sub))).routable_mass
    eplb_sub = tracker.select_hot_subset(0, k_sub)
    eplb_cov = tracker.coverage(0, eplb_sub).routable_mass
    assert static_cov < 0.05
    assert eplb_cov > 0.99


def test_current_platform_reports_unified_stack() -> None:
    p = current_platform()
    assert p.accelerator in ("cuda", "cpu_aura", "cpu", "ascend", "musa")
    assert p.device_name
