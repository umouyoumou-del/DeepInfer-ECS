"""Integration tests for AURA universal multi-ISA CPU backend inside DeepInfer-ECS."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from deepinfer.moe import aura_backend, cpu_avx2


def _make_q8_0(rows: int, cols: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn((rows, cols), generator=g, dtype=torch.float32)
    blocks = cols // 32
    out = bytearray(rows * blocks * 34)
    w_np = w.numpy()
    import numpy as np

    for r in range(rows):
        for b in range(blocks):
            blk = w_np[r, b * 32 : (b + 1) * 32]
            amax = float(np.max(np.abs(blk)))
            d = amax / 127.0 if amax > 0 else 0.0
            inv_d = 1.0 / d if d > 0 else 0.0
            q = np.clip(np.rint(blk * inv_d), -127, 127).astype(np.int8)
            off = (r * blocks + b) * 34
            out[off : off + 2] = np.float16(d).tobytes()
            out[off + 2 : off + 34] = q.tobytes()
    return torch.frombuffer(out, dtype=torch.uint8).clone()


def _make_q4_k(rows: int, cols: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    blocks = cols // 256
    buf = torch.randint(0, 256, (rows * blocks * 144,), generator=g, dtype=torch.uint8)
    # Set valid small FP16 d and dmin per super-block so values stay well-conditioned
    import numpy as np

    arr = buf.numpy()
    d_bytes = np.frombuffer(np.float16(0.02).tobytes(), dtype=np.uint8)
    dm_bytes = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    for sb in range(rows * blocks):
        off = sb * 144
        arr[off : off + 2] = d_bytes
        arr[off + 2 : off + 4] = dm_bytes
    return buf


@pytest.mark.skipif(not aura_backend.available(), reason="libaura shared library unavailable")
def test_aura_info_and_threads() -> None:
    st = aura_backend.info()
    assert st["isa_name"]
    assert st["logical_cores"] >= 1
    assert len(st["supported_isas"]) >= 1
    prev = st["active_threads"]
    try:
        assert aura_backend.set_num_threads(2) == 2
    finally:
        aura_backend.set_num_threads(prev)


@pytest.mark.skipif(not aura_backend.available(), reason="libaura shared library unavailable")
def test_aura_dequant_and_gemv_parity() -> None:
    rows, cols, tokens = 32, 256, 2
    x = torch.randn((tokens, cols), dtype=torch.float32)

    q4 = _make_q4_k(rows, cols, seed=11)
    w4 = aura_backend.dequantize(q4, "Q4_K", out_features=rows, in_features=cols)
    ref4 = x @ w4.T
    act4 = aura_backend.gemv_q4_k(q4, x, rows=rows, cols=cols)
    assert torch.allclose(act4, ref4, atol=1e-3, rtol=1e-3)

    q8 = _make_q8_0(rows, cols, seed=12)
    w8 = aura_backend.dequantize(q8, "Q8_0", out_features=rows, in_features=cols)
    ref8 = x @ w8.T
    act8 = aura_backend.gemv_q8_0(q8, x, rows=rows, cols=cols)
    # VNNI quantizes activations to INT8 (~1% relative error); FP32 SIMD is <1e-3
    cos = F.cosine_similarity(act8.flatten().unsqueeze(0), ref8.flatten().unsqueeze(0)).item()
    assert cos > 0.999


@pytest.mark.skipif(not aura_backend.available(), reason="libaura shared library unavailable")
@pytest.mark.parametrize("down_quant", ["Q4_K", "Q8_0"])
def test_aura_fused_expert_and_cpu_avx2_dispatch(down_quant: str) -> None:
    hidden, inter, tokens = 256, 256, 2
    x = torch.randn((tokens, hidden), dtype=torch.float32)
    gate = _make_q4_k(inter, hidden, seed=21)
    up = _make_q4_k(inter, hidden, seed=22)
    down = _make_q4_k(hidden, inter, seed=23) if down_quant == "Q4_K" else _make_q8_0(hidden, inter, seed=24)

    wg = aura_backend.dequantize(gate, "Q4_K", out_features=inter, in_features=hidden)
    wu = aura_backend.dequantize(up, "Q4_K", out_features=inter, in_features=hidden)
    wd = aura_backend.dequantize(down, down_quant, out_features=hidden, in_features=inter)
    ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T

    out = cpu_avx2.fused_expert_chunk(
        gate,
        up,
        down,
        x,
        gate_rows=inter,
        gate_in_features=hidden,
        down_rows=hidden,
        down_in_features=inter,
        down_quant_type=down_quant,
        tokens=tokens,
    )
    cos = F.cosine_similarity(out.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)).item()
    assert cos > 0.999
    assert cpu_avx2.cpu_info()["aura_available"] is True


@pytest.mark.skipif(not aura_backend.available(), reason="libaura shared library unavailable")
def test_aura_sdpa_gqa_causal_matches_torch() -> None:
    q_len, kv_len, n_heads, n_kv_heads, head_dim = 16, 64, 8, 2, 64
    g = torch.Generator().manual_seed(99)
    q = torch.randn((q_len, n_heads, head_dim), generator=g, dtype=torch.float32)
    k = torch.randn((kv_len, n_kv_heads, head_dim), generator=g, dtype=torch.float32)
    v = torch.randn((kv_len, n_kv_heads, head_dim), generator=g, dtype=torch.float32)

    out_aura = aura_backend.sdpa(q, k, v, causal=True)

    # Reference GQA causal attention in PyTorch
    group = n_heads // n_kv_heads
    k_rep = k.repeat_interleave(group, dim=1).permute(1, 0, 2)  # [H, KV, D]
    v_rep = v.repeat_interleave(group, dim=1).permute(1, 0, 2)  # [H, KV, D]
    q_t = q.permute(1, 0, 2)  # [H, Q, D]
    scores = torch.matmul(q_t, k_rep.transpose(-2, -1)) / math.sqrt(head_dim)
    offset = kv_len - q_len
    mask = torch.ones((q_len, kv_len), dtype=torch.bool).triu(diagonal=offset + 1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    ref = torch.matmul(F.softmax(scores, dim=-1), v_rep).permute(1, 0, 2)

    assert torch.allclose(out_aura, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not aura_backend.available(), reason="libaura shared library unavailable")
def test_aura_gemm_f32_and_sdpa_mla_parity() -> None:
    g = torch.Generator().manual_seed(123)
    # 1. FP32 GEMM (A @ B^T)
    a = torch.randn((16, 256), generator=g, dtype=torch.float32)
    b = torch.randn((64, 256), generator=g, dtype=torch.float32)
    ref_mm = a @ b.T
    act_mm = aura_backend.gemm_f32(a, b)
    assert torch.allclose(act_mm, ref_mm, atol=1e-4, rtol=1e-4)

    # 2. Asymmetric MLA FlashAttention (DeepSeek-V2-Lite shapes: qk_dim=192, v_dim=128)
    q_len, kv_len, n_heads, qk_dim, v_dim = 8, 32, 16, 192, 128
    q = torch.randn((q_len, n_heads, qk_dim), generator=g, dtype=torch.float32)
    k = torch.randn((kv_len, n_heads, qk_dim), generator=g, dtype=torch.float32)
    v = torch.randn((kv_len, n_heads, v_dim), generator=g, dtype=torch.float32)
    scale = 1.0 / math.sqrt(qk_dim)
    out_aura = aura_backend.sdpa_mla(q, k, v, scale=scale, causal=True)

    scores = torch.matmul(q.permute(1, 0, 2), k.permute(1, 2, 0)) * scale
    offset = kv_len - q_len
    mask = torch.ones((q_len, kv_len), dtype=torch.bool).triu(diagonal=offset + 1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    ref = torch.matmul(F.softmax(scores, dim=-1), v.permute(1, 0, 2)).permute(1, 0, 2)
    assert torch.allclose(out_aura, ref, atol=1e-4, rtol=1e-4)
