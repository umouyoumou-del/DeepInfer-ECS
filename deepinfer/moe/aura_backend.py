"""AURA (Aether Unified Runtime Architecture) universal multi-ISA CPU backend for DeepInfer-ECS.

Locates or compiles ``libaura.so`` (x86_64 SSE2/SSE4.2/AVX/AVX2+FMA/AVX-512F/AVX-512 VNNI,
ARM64 NEON/SVE, RISC-V RVV, LoongArch LSX, or OpenMP scalar fallback) and exposes PyTorch
tensor wrappers for quantized GEMV, fused MoE SwiGLU, dequantization, and FlashAttention SDPA.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LOAD_TRIED = False

_BLOCK_BYTES = {"Q4_K": (256, 144), "Q8_0": (32, 34)}


class _AuraInfo(ctypes.Structure):
    _fields_ = [
        ("isa", ctypes.c_int),
        ("isa_name", ctypes.c_char_p),
        ("arch", ctypes.c_char_p),
        ("isa_mask", ctypes.c_uint32),
        ("logical_cores", ctypes.c_int),
        ("active_threads", ctypes.c_int),
    ]


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    if env_dir := os.environ.get("AURA_DIR"):
        dirs.append(Path(env_dir).expanduser())
    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    parent = repo_root.parent
    dirs.extend(
        [
            repo_root / "third_party" / "AURA",
            parent / "AURA",
            parent / "aura_repo",
            Path("/root/aura_repo"),
            Path("/opt/aura"),
            Path.home() / "AURA",
            Path.home() / "aura_repo",
        ]
    )
    return dirs


def _compile_from_dir(aura_dir: Path) -> Path | None:
    src = aura_dir / "src" / "aura.cpp"
    inc = aura_dir / "include"
    if not (src.exists() and (inc / "aura.h").exists()):
        return None
    compiler = os.environ.get("DEEPINFER_CPU_AVX2_COMPILER") or shutil.which("g++")
    if not compiler:
        return None
    digest = hashlib.sha1(src.read_bytes() + (inc / "aura.h").read_bytes()).hexdigest()[:10]
    suffix = ".dll" if os.name == "nt" else ".so"
    target = Path(tempfile.gettempdir()) / f"libaura_{digest}{suffix}"
    if target.exists() and target.stat().st_mtime >= src.stat().st_mtime:
        return target
    cmd = [
        compiler,
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-fopenmp",
        f"-I{inc}",
        "-shared",
        "-o",
        str(target),
        str(src),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    if res.returncode != 0:
        return None
    return target


def _discover_lib() -> Path | None:
    if env_path := os.environ.get("AURA_LIB_PATH"):
        p = Path(env_path).expanduser()
        if p.exists():
            return p
    names = ("aura.dll", "libaura.dll") if os.name == "nt" else ("libaura.so", "libaura.dylib")
    for d in _candidate_dirs():
        if not d.exists():
            continue
        for name in names:
            cand = d / name
            if cand.exists():
                return cand
    for d in _candidate_dirs():
        if d.exists():
            built = _compile_from_dir(d)
            if built is not None:
                return built
    return None


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.aura_info.argtypes = [ctypes.POINTER(_AuraInfo)]
    lib.aura_info.restype = None
    lib.aura_isa_name.argtypes = [ctypes.c_int]
    lib.aura_isa_name.restype = ctypes.c_char_p
    lib.aura_select_isa.argtypes = [ctypes.c_int]
    lib.aura_select_isa.restype = ctypes.c_int
    lib.aura_set_threads.argtypes = [ctypes.c_int]
    lib.aura_set_threads.restype = ctypes.c_int
    lib.aura_gemm_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.aura_gemv_q8_0.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.aura_gemv_q4_k.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.aura_moe_swiglu_q4_k.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.aura_quantize_q8_0.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.aura_dequant_q8_0.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.aura_dequant_q4_k.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.aura_silu_mul_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    if hasattr(lib, "aura_sdpa_f32"):
        lib.aura_sdpa_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int,
        ]
    if hasattr(lib, "aura_sdpa_mla_f32"):
        lib.aura_sdpa_mla_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int,
        ]
    return lib


def _load() -> ctypes.CDLL:
    global _LIB, _LIB_PATH, _LOAD_TRIED
    if _LIB is not None:
        return _LIB
    if _LOAD_TRIED:
        raise RuntimeError("AURA library unavailable")
    _LOAD_TRIED = True
    path = _discover_lib()
    if path is None:
        raise FileNotFoundError("libaura shared library not found")
    _LIB = _bind(ctypes.CDLL(str(path)))
    _LIB_PATH = path
    return _LIB


def available() -> bool:
    if os.environ.get("DEEPINFER_DISABLE_AURA", "").strip().lower() in ("1", "true", "yes"):
        return False
    try:
        _load()
        return True
    except Exception:  # noqa: BLE001
        return False


def info() -> dict[str, Any]:
    lib = _load()
    st = _AuraInfo()
    lib.aura_info(ctypes.byref(st))
    supported = [
        lib.aura_isa_name(i).decode("utf-8")
        for i in range(16)
        if (st.isa_mask & (1 << i))
    ]
    return {
        "arch": st.arch.decode("utf-8") if st.arch else "unknown",
        "isa": int(st.isa),
        "isa_name": st.isa_name.decode("utf-8") if st.isa_name else "unknown",
        "supported_isas": supported,
        "logical_cores": int(st.logical_cores),
        "active_threads": int(st.active_threads),
        "lib_path": str(_LIB_PATH) if _LIB_PATH else "",
    }


def set_num_threads(num_threads: int) -> int:
    lib = _load()
    return int(lib.aura_set_threads(max(1, int(num_threads))))


def dequantize(
    packed: torch.Tensor,
    quant_type: str,
    *,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    qtype = quant_type.upper()
    if qtype not in _BLOCK_BYTES:
        raise NotImplementedError(f"AURA dequant does not support {qtype}")
    lib = _load()
    block_size, block_bytes = _BLOCK_BYTES[qtype]
    if in_features % block_size:
        raise ValueError(f"{qtype} in_features must be divisible by {block_size}")
    blocks = in_features // block_size
    expected = out_features * blocks * block_bytes
    if packed.numel() != expected:
        raise ValueError(f"{qtype} packed byte mismatch: got {packed.numel()}, expected {expected}")
    packed_cpu = packed.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    output = torch.empty((out_features, in_features), dtype=torch.float32, device="cpu")
    fn = lib.aura_dequant_q4_k if qtype == "Q4_K" else lib.aura_dequant_q8_0
    fn(
        ctypes.c_void_p(packed_cpu.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        int(out_features),
        int(in_features),
    )
    return output


def gemv_q4_k(
    packed: torch.Tensor,
    x: torch.Tensor,
    *,
    rows: int,
    cols: int,
) -> torch.Tensor:
    lib = _load()
    if cols % 256:
        raise ValueError("AURA Q4_K GEMV requires 256-aligned cols")
    w = packed.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
    tokens = int(x_cpu.shape[0]) if x_cpu.ndim == 2 else 1
    out = torch.empty((tokens, rows), dtype=torch.float32, device="cpu")
    lib.aura_gemv_q4_k(
        ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(x_cpu.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(rows),
        int(cols),
        int(tokens),
    )
    return out


def gemv_q8_0(
    packed: torch.Tensor,
    x: torch.Tensor,
    *,
    rows: int,
    cols: int,
) -> torch.Tensor:
    lib = _load()
    if cols % 32:
        raise ValueError("AURA Q8_0 GEMV requires 32-aligned cols")
    w = packed.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
    tokens = int(x_cpu.shape[0]) if x_cpu.ndim == 2 else 1
    out = torch.empty((tokens, rows), dtype=torch.float32, device="cpu")
    lib.aura_gemv_q8_0(
        ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(x_cpu.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(rows),
        int(cols),
        int(tokens),
    )
    return out


def fused_expert_chunk(
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    x: torch.Tensor,
    *,
    gate_rows: int,
    gate_in_features: int,
    down_rows: int,
    down_in_features: int,
    down_quant_type: str,
    tokens: int,
) -> torch.Tensor:
    """Run fused MoE SwiGLU expert via AURA (supports Q4_K and Q8_0 down projection)."""
    lib = _load()
    qdown = down_quant_type.upper()
    if qdown not in ("Q4_K", "Q8_0"):
        raise NotImplementedError(f"AURA fused_expert_chunk does not support {qdown}")
    if gate_in_features % 256:
        raise ValueError("AURA gate/up expects a 256-aligned input")
    gate_c = gate.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    up_c = up.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    down_c = down.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    x_c = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tuple(x_c.shape) != (tokens, gate_in_features):
        raise ValueError("CPU fused input shape mismatch")
    out = torch.empty((tokens, down_rows), dtype=torch.float32, device="cpu")
    if qdown == "Q8_0" and down_rows == gate_in_features and down_in_features == gate_rows:
        lib.aura_moe_swiglu_q4_k(
            ctypes.c_void_p(gate_c.data_ptr()),
            ctypes.c_void_p(up_c.data_ptr()),
            ctypes.c_void_p(down_c.data_ptr()),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(gate_rows),
            int(gate_in_features),
            int(tokens),
        )
        return out
    g_act = torch.empty((tokens, gate_rows), dtype=torch.float32, device="cpu")
    u_act = torch.empty((tokens, gate_rows), dtype=torch.float32, device="cpu")
    h_act = torch.empty((tokens, gate_rows), dtype=torch.float32, device="cpu")
    lib.aura_gemv_q4_k(
        ctypes.c_void_p(gate_c.data_ptr()),
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(g_act.data_ptr()),
        int(gate_rows),
        int(gate_in_features),
        int(tokens),
    )
    lib.aura_gemv_q4_k(
        ctypes.c_void_p(up_c.data_ptr()),
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(u_act.data_ptr()),
        int(gate_rows),
        int(gate_in_features),
        int(tokens),
    )
    lib.aura_silu_mul_f32(
        ctypes.c_void_p(g_act.data_ptr()),
        ctypes.c_void_p(u_act.data_ptr()),
        ctypes.c_void_p(h_act.data_ptr()),
        int(tokens * gate_rows),
    )
    down_fn = lib.aura_gemv_q4_k if qdown == "Q4_K" else lib.aura_gemv_q8_0
    down_fn(
        ctypes.c_void_p(down_c.data_ptr()),
        ctypes.c_void_p(h_act.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(down_rows),
        int(down_in_features),
        int(tokens),
    )
    return out


def sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """CPU FlashAttention / GQA scaled dot-product attention via AURA.

    Shapes:
      q: ``[q_len, n_heads, head_dim]``
      k, v: ``[kv_len, n_kv_heads, head_dim]``
    """
    lib = _load()
    if not hasattr(lib, "aura_sdpa_f32"):
        raise NotImplementedError("Loaded libaura does not export aura_sdpa_f32 (requires AURA >= 0.3)")
    q_c = q.detach().to(device="cpu", dtype=torch.float32).contiguous()
    k_c = k.detach().to(device="cpu", dtype=torch.float32).contiguous()
    v_c = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
    q_len, n_heads, head_dim = q_c.shape
    kv_len, n_kv_heads, k_dim = k_c.shape
    if k_dim != head_dim or tuple(v_c.shape) != (kv_len, n_kv_heads, head_dim):
        raise ValueError("AURA SDPA Q/K/V shape mismatch")
    sc = float(scale) if scale is not None else (1.0 / math.sqrt(head_dim))
    out = torch.empty((q_len, n_heads, head_dim), dtype=torch.float32, device="cpu")
    lib.aura_sdpa_f32(
        ctypes.c_void_p(q_c.data_ptr()),
        ctypes.c_void_p(k_c.data_ptr()),
        ctypes.c_void_p(v_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(q_len),
        int(kv_len),
        int(n_heads),
        int(n_kv_heads),
        int(head_dim),
        ctypes.c_float(sc),
        1 if causal else 0,
    )
    return out






def gemm_f32(a: torch.Tensor, b_nt: torch.Tensor) -> torch.Tensor:
    """Compute FP32 C[M, N] = A[M, K] @ B[N, K]^T via libaura aura_gemm_f32."""
    lib = _load()
    a_c = a.detach().to(device="cpu", dtype=torch.float32).contiguous()
    b_c = b_nt.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if a_c.ndim != 2 or b_c.ndim != 2 or a_c.shape[1] != b_c.shape[1]:
        raise ValueError(f"AURA gemm_f32 shape mismatch: A={tuple(a_c.shape)}, B={tuple(b_c.shape)}")
    m, k = int(a_c.shape[0]), int(a_c.shape[1])
    n = int(b_c.shape[0])
    out = torch.empty((m, n), dtype=torch.float32, device="cpu")
    lib.aura_gemm_f32(
        ctypes.c_void_p(a_c.data_ptr()),
        ctypes.c_void_p(b_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        m,
        n,
        k,
    )
    return out


def sdpa_mla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """CPU FlashAttention for MLA / asymmetric head dims (qk_dim != v_dim) via AURA.

    Shapes:
      q: ``[q_len, n_heads, qk_dim]``
      k: ``[kv_len, n_kv_heads, qk_dim]``
      v: ``[kv_len, n_kv_heads, v_dim]``
    """
    lib = _load()
    if not hasattr(lib, "aura_sdpa_mla_f32"):
        raise NotImplementedError("Loaded libaura does not export aura_sdpa_mla_f32")
    q_c = q.detach().to(device="cpu", dtype=torch.float32).contiguous()
    k_c = k.detach().to(device="cpu", dtype=torch.float32).contiguous()
    v_c = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
    q_len, n_heads, qk_dim = q_c.shape
    kv_len, n_kv_heads, k_dim = k_c.shape
    v_kv_len, v_heads, v_dim = v_c.shape
    if k_dim != qk_dim or v_kv_len != kv_len or v_heads != n_kv_heads:
        raise ValueError("AURA sdpa_mla Q/K/V shape mismatch")
    sc = float(scale) if scale is not None else (1.0 / math.sqrt(qk_dim))
    out = torch.empty((q_len, n_heads, v_dim), dtype=torch.float32, device="cpu")
    lib.aura_sdpa_mla_f32(
        ctypes.c_void_p(q_c.data_ptr()),
        ctypes.c_void_p(k_c.data_ptr()),
        ctypes.c_void_p(v_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(q_len),
        int(kv_len),
        int(n_heads),
        int(n_kv_heads),
        int(qk_dim),
        int(v_dim),
        ctypes.c_float(sc),
        1 if causal else 0,
    )
    return out


def quantize_q8_0(weight_f32: torch.Tensor) -> torch.Tensor:
    """Quantize a 2D FP32 weight matrix [rows, cols] into packed Q8_0 uint8 bytes via AURA."""
    lib = _load()
    w = weight_f32.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if w.ndim != 2:
        raise ValueError(f"quantize_q8_0 expects 2D tensor, got {tuple(w.shape)}")
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if cols % 32:
        raise ValueError(f"Q8_0 cols must be divisible by 32, got {cols}")
    packed = torch.empty((rows * (cols // 32) * 34,), dtype=torch.uint8, device="cpu")
    lib.aura_quantize_q8_0(
        ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(packed.data_ptr()),
        rows,
        cols,
    )
    return packed


def bind_linear(
    module: Any,
    packed: torch.Tensor,
    quant_type: str,
    *,
    out_features: int,
    in_features: int,
) -> None:
    """Bind an nn.Linear's forward() to run AURA quantized GEMV directly on CPU."""
    qtype = quant_type.upper()
    if qtype == "F32":
        w_f32 = packed.detach().to(device="cpu", dtype=torch.float32).contiguous()
        rows = int(out_features)
        cols = int(in_features)
        def _aura_f32_forward(x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            orig_dtype = x.dtype
            out = gemm_f32(x.reshape(-1, cols), w_f32)
            if getattr(module, "bias", None) is not None:
                out = out + module.bias.detach().to(device="cpu", dtype=torch.float32)
            return out.reshape(*orig_shape[:-1], rows).to(dtype=orig_dtype)
        module._aura_qtype = "F32"
        module.forward = _aura_f32_forward
        return
    if qtype == "Q4_K":
        gemv_fn = gemv_q4_k
    elif qtype == "Q8_0":
        gemv_fn = gemv_q8_0
    else:
        raise NotImplementedError(f"bind_linear does not support {qtype}")
    packed_cpu = packed.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    rows = int(out_features)
    cols = int(in_features)

    def _aura_linear_forward(x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = x.reshape(-1, cols)
        out = gemv_fn(packed_cpu, x2d, rows=rows, cols=cols)
        if getattr(module, "bias", None) is not None:
            out = out + module.bias.detach().to(device="cpu", dtype=torch.float32)
        return out.reshape(*orig_shape[:-1], rows).to(dtype=orig_dtype)

    module._aura_packed = packed_cpu
    module._aura_qtype = qtype
    module.forward = _aura_linear_forward


__all__ = [
    "available",
    "bind_linear",
    "dequantize",
    "fused_expert_chunk",
    "gemm_f32",
    "gemv_q4_k",
    "gemv_q8_0",
    "info",
    "quantize_q8_0",
    "sdpa",
    "sdpa_mla",
    "set_num_threads",
]
