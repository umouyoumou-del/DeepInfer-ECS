"""Q4_K / Q6_K / IQ4_XS / Q8_0 GEMV + dequant kernels of the fast Qwen3.5 path vs. gguf-py."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cupy")
gguf = pytest.importorskip("gguf")

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("CUDA required", allow_module_level=True)

from deepinfer.qwen35 import kernels as K  # noqa: E402


def _random_q4k(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    nsb = rows * cols // 256
    raw = rng.integers(0, 256, size=(nsb, 144), dtype=np.uint8)
    d = (rng.random(nsb, dtype=np.float32) * 0.01 + 1e-4).astype(np.float16)
    dmin = (rng.random(nsb, dtype=np.float32) * 0.01).astype(np.float16)
    raw[:, 0:2] = d.view(np.uint8).reshape(nsb, 2)
    raw[:, 2:4] = dmin.view(np.uint8).reshape(nsb, 2)
    return raw.reshape(rows, cols // 256 * 144)


def _random_q6k(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    nsb = rows * cols // 256
    raw = rng.integers(0, 256, size=(nsb, 210), dtype=np.uint8)
    d = (rng.random(nsb, dtype=np.float32) * 0.002 + 1e-4).astype(np.float16)
    raw[:, 208:210] = d.view(np.uint8).reshape(nsb, 2)
    return raw.reshape(rows, cols // 256 * 210)


def _random_iq4xs(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    nsb = rows * cols // 256
    raw = rng.integers(0, 256, size=(nsb, 136), dtype=np.uint8)
    d = (rng.random(nsb, dtype=np.float32) * 0.0005 + 1e-5).astype(np.float16)
    raw[:, 0:2] = d.view(np.uint8).reshape(nsb, 2)
    return raw.reshape(rows, cols // 256 * 136)


def _random_q8_0(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    nblk = rows * cols // 32
    raw = rng.integers(0, 256, size=(nblk, 34), dtype=np.uint8)
    d = (rng.random(nblk, dtype=np.float32) * 0.0005 + 1e-5).astype(np.float16)
    raw[:, 0:2] = d.view(np.uint8).reshape(nblk, 2)
    return raw.reshape(rows, cols // 32 * 34)


_RANDOM = {K.GGML_Q4_K: _random_q4k, K.GGML_Q6_K: _random_q6k, K.GGML_IQ4_XS: _random_iq4xs,
           K.GGML_Q8_0: _random_q8_0}
ALL_TYPES = [K.GGML_Q4_K, K.GGML_Q6_K, K.GGML_IQ4_XS, K.GGML_Q8_0]


def _raw(qtype: int, rows: int, cols: int, rng) -> np.ndarray:
    return _RANDOM[qtype](rows, cols, rng)


def _qtensor(qtype: int, raw: np.ndarray, rows: int, cols: int):
    t = torch.from_numpy(raw.reshape(-1).copy()).cuda()
    return K.QTensor.from_raw(qtype, rows, cols, t)


@pytest.mark.parametrize("qtype", ALL_TYPES)
def test_repacked_dequant_matches_gguf(qtype):
    rng = np.random.default_rng(0)
    rows, cols = 48, 1024
    raw = _raw(qtype, rows, cols, rng)
    ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType(qtype)).astype(np.float32)
    qt = _qtensor(qtype, raw, rows, cols)
    out = qt.dequant(dtype=torch.float32).cpu().numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6)
    half = qt.dequant(dtype=torch.float16).float().cpu().numpy()
    np.testing.assert_allclose(half, ref, rtol=2e-3, atol=1e-4)
    part = qt.dequant(dtype=torch.float32, row0=13, nrows=21).cpu().numpy()     # row range (prefill chunks)
    np.testing.assert_allclose(part, ref[13:34], rtol=1e-5, atol=1e-6)


def test_embed_q4k_rows():
    rng = np.random.default_rng(5)
    rows, cols = 20, 512
    raw = _random_q4k(rows, cols, rng)
    ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q4_K).astype(np.float32)
    w = torch.from_numpy(raw.reshape(-1).copy()).cuda()
    ids = torch.tensor([3, 0, 19, 3], dtype=torch.int64, device="cuda")
    out = torch.empty(4, cols, device="cuda")
    K.launch("embed_q4k", 4, 256, (K.ptr(w), K.ptr(ids), np.int32(cols), K.ptr(out)))
    np.testing.assert_allclose(out.cpu().numpy(), ref[[3, 0, 19, 3]], rtol=1e-6, atol=1e-7)


def test_quant_a8_modes():
    rng = np.random.default_rng(1)
    T, k = 3, 2048
    x = torch.from_numpy(rng.standard_normal((T, k)).astype(np.float32)).cuda()
    w = torch.from_numpy(rng.random(k).astype(np.float32) + 0.5).cuda()
    act = K.Act8(T, k, "cuda")
    K.quant_a8(x, act, norm_w=w, eps=1e-6)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    deq = act.dequant()
    assert torch.allclose(deq, ref, atol=float(ref.abs().max()) / 100)
    # half sums in the records match the stored int8 values
    idx = torch.arange(k, device="cuda")
    q = act.q[:, idx + 32 * (idx >> 7)].float().view(T, k // 256, 4, 2, 2, 16)   # b, j, sub-block(lo/hi), half, 16
    rec = act.r.view(T, k // 256, 4, 2, 4)                                        # b, j, h, [dlo, dhi, slo, shi]
    for h in (0, 1):
        slo = q[:, :, :, 0, h].sum(-1) * rec[:, :, :, h, 0]
        shi = q[:, :, :, 1, h].sum(-1) * rec[:, :, :, h, 1]
        assert torch.allclose(rec[:, :, :, h, 2], slo, rtol=1e-6, atol=1e-6)
        assert torch.allclose(rec[:, :, :, h, 3], shi, rtol=1e-6, atol=1e-6)
    x2 = torch.from_numpy(rng.standard_normal((T, k)).astype(np.float32)).cuda()
    K.quant_a8(x, act, x2=x2)
    ref = torch.nn.functional.silu(x) * x2
    assert torch.allclose(act.dequant(), ref, atol=float(ref.abs().max()) / 100)


@pytest.mark.parametrize("rpl", [1, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 3, 4])
def test_multi_segment_gemv(T, rpl):
    rng = np.random.default_rng(2 + T + 10 * rpl)
    k = 2048
    shapes = [(K.GGML_Q4_K, 96), (K.GGML_Q6_K, 48), (K.GGML_IQ4_XS, 32), (K.GGML_Q8_0, 16)]
    mats, refs, outs = [], [], []
    for qtype, rows in shapes:
        raw = _raw(qtype, rows, k, rng)
        refs.append(gguf.quants.dequantize(raw, gguf.GGMLQuantizationType(qtype)).astype(np.float64))
        mats.append(_qtensor(qtype, raw, rows, k))
        outs.append(torch.full((T, rows), 0.5, dtype=torch.float32, device="cuda"))
    x = torch.from_numpy(rng.standard_normal((T, k)).astype(np.float32)).cuda()
    act = K.Act8(4, k, "cuda")
    K.quant_a8(x, act, n=T)
    accumulate = [False, True, False, True]
    plan = K.GemvPlan([(m, o, a) for m, o, a in zip(mats, outs, accumulate)], act, T, rows_per_lane=rpl)
    plan()
    torch.cuda.synchronize()
    xq = act.dequant(T).double().cpu().numpy()
    for ref, out, acc in zip(refs, outs, accumulate):
        want = xq @ ref.T + (0.5 if acc else 0.0)
        got = out.double().cpu().numpy()
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-4 * np.abs(want).max())
        exact = x.double().cpu().numpy() @ ref.T + (0.5 if acc else 0.0)
        assert np.abs(got - exact).max() < 0.05 * np.abs(exact).max()


@pytest.mark.parametrize("T", [1, 2])
def test_wide_gemv_uses_512_thread_blocks(T):
    """K = 17408 (Qwen3.8-27B ffn_down): at T = 2 one 256-thread block fills an SM's shared memory."""
    rng = np.random.default_rng(40 + T)
    k, rows = 17408, 64
    raw = _raw(K.GGML_IQ4_XS, rows, k, rng)
    ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.IQ4_XS).astype(np.float64)
    mat = _qtensor(K.GGML_IQ4_XS, raw, rows, k)
    x = torch.from_numpy(rng.standard_normal((T, k)).astype(np.float32)).cuda()
    act = K.Act8(T, k, "cuda")
    K.quant_a8(x, act, n=T)
    out = torch.zeros(T, rows, device="cuda")
    plan = K.GemvPlan([(mat, out, False)], act, T)
    assert plan.threads == (512 if T == 2 else 256)
    plan()
    torch.cuda.synchronize()
    want = act.dequant(T).double().cpu().numpy() @ ref.T
    np.testing.assert_allclose(out.double().cpu().numpy(), want, rtol=2e-4, atol=2e-4 * np.abs(want).max())
