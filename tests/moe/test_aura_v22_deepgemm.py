"""Integration tests for AURA v2.2.0 DeepGEMM two-level VNNI & grouped MoE kernels in DeepInfer-ECS."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from deepinfer.ling3.int4 import dequant_int4, quantize_int4
from deepinfer.ling3.runtime import Ling3Runtime, SamplingParams
from deepinfer.moe import aether_ctrl, aura_backend
from tests.moe.test_aura_v21_mimicat import _tiny_int4_cfg, _tiny_int4_ckpt


@pytest.mark.skipif(not aura_backend.has_deepgemm(), reason="AURA v2.2.0 DeepGEMM kernels unavailable")
def test_deepgemm_two_level_vnni_and_grouped_primitives() -> None:
    if aether_ctrl.available():
        assert aether_ctrl.version() >= "2.2.0-init.ae"
        assert aether_ctrl.deepgemm_select_block_n(224, n_threads=2) == 112
        assert aether_ctrl.deepgemm_use_vnni_promo(6, 32, 2560) is True
        assert aether_ctrl.deepgemm_moe_layout(1, 64, is_graph_decode=True) == 0

    g = torch.Generator().manual_seed(2026)
    # 1. Dense Two-Level Promoted INT4 Linear (specialized K=2560)
    w_raw = torch.randn(192, 2560, generator=g) * 0.05
    wp, ws = quantize_int4(w_raw, group=32)
    w_ref = dequant_int4(wp, ws, 32, dtype=torch.float32)
    x = torch.randn(6, 2560, generator=g, dtype=torch.float32)
    y_dg = aura_backend.deepgemm_int4_linear(x, wp, ws, group_size=32)
    y_ref = x @ w_ref.T
    assert F.cosine_similarity(y_dg.flatten().unsqueeze(0), y_ref.flatten().unsqueeze(0)).item() > 0.9999

    # 2. M-Grouped Contiguous & Masked + K-Grouped TN Weight-Grad
    E, N, K = 6, 96, 128
    wps, wss, wrefs = [], [], []
    for _ in range(E):
        p, s = quantize_int4(torch.randn(N, K, generator=g) * 0.08, group=32)
        wps.append(p); wss.append(s); wrefs.append(dequant_int4(p, s, 32, torch.float32))
    wp_e, ws_e = torch.stack(wps), torch.stack(wss)

    offs = torch.tensor([0, 3, 3, 8, 9, 9, 12], dtype=torch.int32)
    xc = torch.randn(12, K, generator=g, dtype=torch.float32)
    yc = aura_backend.deepgemm_m_grouped_contiguous_int4(xc, wp_e, ws_e, offs, group_size=32)
    for e in range(E):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        if s1 > s0:
            yr = xc[s0:s1] @ wrefs[e].T
            assert F.cosine_similarity(yc[s0:s1].flatten().unsqueeze(0), yr.flatten().unsqueeze(0)).item() > 0.9999

    xm = torch.randn(E, 5, K, generator=g, dtype=torch.float32)
    mm = torch.tensor([2, 0, 5, 1, 0, 3], dtype=torch.int32)
    ym = aura_backend.deepgemm_m_grouped_masked_int4(xm, wp_e, ws_e, mm, group_size=32)
    for e in range(E):
        vm = int(mm[e])
        if vm > 0:
            yr = xm[e, :vm] @ wrefs[e].T
            assert F.cosine_similarity(ym[e, :vm].flatten().unsqueeze(0), yr.flatten().unsqueeze(0)).item() > 0.9999

    ac = torch.randn(12, 8, generator=g, dtype=torch.float32)
    bc = torch.randn(12, 32, generator=g, dtype=torch.float32)
    dw = aura_backend.deepgemm_k_grouped_tn(ac, bc, offs)
    for e in range(E):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        want = ac[s0:s1].T @ bc[s0:s1] if s1 > s0 else torch.zeros(8, 32)
        torch.testing.assert_close(dw[e], want, rtol=1e-5, atol=1e-5)

    # 3. BF16 Ling3Runtime end-to-end auto-dispatch to deepgemm_ling3_moe
    cfg = _tiny_int4_cfg()
    ck = _tiny_int4_ckpt(cfg, seed=23)
    rt = Ling3Runtime("", device="cpu", dtype=torch.bfloat16, getter=ck.__getitem__, cfg=cfg, log=None, fast=False)
    toks, stats = rt.generate([2, 6, 10, 14, 18], SamplingParams(temperature=0.0), max_new_tokens=3)
    assert len(toks) == 3 and stats.completion_tokens == 3
