"""AURA (Aether Unified Runtime Architecture) universal multi-ISA CPU backend for DeepInfer-ECS.

Locates or compiles ``libaura.so`` (x86_64 SSE2/SSE4.2/AVX/AVX2+FMA/AVX-512F/AVX-512 VNNI,
ARM64 NEON/SVE, RISC-V RVV, LoongArch LSX, or OpenMP scalar fallback) and exposes PyTorch
tensor wrappers for:
  - GGUF quantized GEMV & fused MoE SwiGLU (Q4_K / Q8_0) + cross-device hybrid ``bind_linear``
  - FlashAttention GQA & asymmetric MLA SDPA
  - Ling-3.0 / MimiCat V1 ``compressed-tensors`` ``pack-quantized`` INT4 linear, Clamped SwiGLU
    Grouped MoE forward, activation-free exact ``dx``/``dwts`` autograd backward, and single-pass
    SIMD host AdamW (AURA >= v2.1.0).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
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


def _exec_safe_cache_dir(aura_dir: Path) -> Path:
    """Return a dlopen-safe cache directory (never /tmp, which may be mounted noexec)."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    for cand in (base / "aura", aura_dir / "build"):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue
    return aura_dir


def _compile_from_dir(aura_dir: Path) -> Path | None:
    src = aura_dir / "src" / "aura.cpp"
    v21 = aura_dir / "src" / "aura_v21_ling3_int4.cpp"
    v22 = aura_dir / "src" / "aura_v22_deepgemm.cpp"
    inc = aura_dir / "include"
    if not (src.exists() and (inc / "aura.h").exists()):
        return None
    compiler = os.environ.get("DEEPINFER_CPU_AVX2_COMPILER") or shutil.which("g++")
    if not compiler:
        return None
    srcs = [src] + [p for p in (v21, v22) if p.exists()]
    hasher = hashlib.sha1((inc / "aura.h").read_bytes())
    newest_mtime = (inc / "aura.h").stat().st_mtime
    for s in srcs:
        hasher.update(s.read_bytes())
        newest_mtime = max(newest_mtime, s.stat().st_mtime)
    digest = hasher.hexdigest()[:10]
    suffix = ".dll" if os.name == "nt" else ".so"
    target = _exec_safe_cache_dir(aura_dir) / f"libaura_{digest}{suffix}"
    if target.exists() and target.stat().st_mtime >= newest_mtime:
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
        *(str(s) for s in srcs),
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
    # v2.1.0 Ling-3.0 / MimiCat V1 INT4 MoE & Streaming LoRA
    if hasattr(lib, "aura_dequant_pack_int4_bf16_f32"):
        lib.aura_dequant_pack_int4_bf16_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.aura_dequant_pack_int4_bf16_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_gemm_pack_int4_bf16_f32"):
        lib.aura_gemm_pack_int4_bf16_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.aura_gemm_pack_int4_bf16_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_moe_ling3_int4_grouped_f32"):
        lib.aura_moe_ling3_int4_grouped_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        lib.aura_moe_ling3_int4_grouped_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_moe_ling3_int4_bwd_dx_f32"):
        lib.aura_moe_ling3_int4_bwd_dx_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        lib.aura_moe_ling3_int4_bwd_dx_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_opt_adamw_step_f32"):
        lib.aura_opt_adamw_step_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
        ]
        lib.aura_opt_adamw_step_f32.restype = ctypes.c_int
    # v2.2.0 DeepGEMM Two-Level VNNI & Grouped MoE Engine
    if hasattr(lib, "aura_deepgemm_pack_int4_f32"):
        lib.aura_deepgemm_pack_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.aura_deepgemm_pack_int4_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_deepgemm_m_grouped_contiguous_int4_f32"):
        lib.aura_deepgemm_m_grouped_contiguous_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.aura_deepgemm_m_grouped_contiguous_int4_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_deepgemm_m_grouped_masked_int4_f32"):
        lib.aura_deepgemm_m_grouped_masked_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.aura_deepgemm_m_grouped_masked_int4_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_deepgemm_k_grouped_tn_f32"):
        lib.aura_deepgemm_k_grouped_tn_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.aura_deepgemm_k_grouped_tn_f32.restype = ctypes.c_int
    if hasattr(lib, "aura_deepgemm_moe_ling3_int4_f32"):
        lib.aura_deepgemm_moe_ling3_int4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        lib.aura_deepgemm_moe_ling3_int4_f32.restype = ctypes.c_int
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


def has_deepgemm() -> bool:
    """Return True if AURA >= v2.2.0 DeepGEMM two-level VNNI & grouped MoE kernels are loaded."""
    if not available():
        return False
    lib = _load()
    return hasattr(lib, 'aura_deepgemm_pack_int4_f32') and hasattr(lib, 'aura_deepgemm_moe_ling3_int4_f32')


def has_ling3_int4() -> bool:
    """Return True if AURA >= v2.1.0 Ling-3.0 / MimiCat V1 INT4 MoE & LoRA kernels are loaded."""
    if not available():
        return False
    lib = _load()
    return (
        hasattr(lib, "aura_moe_ling3_int4_grouped_f32")
        and hasattr(lib, "aura_moe_ling3_int4_bwd_dx_f32")
        and hasattr(lib, "aura_opt_adamw_step_f32")
    )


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
        "ling3_int4": has_ling3_int4(),
        "deepgemm": has_deepgemm(),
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
    """CPU FlashAttention / GQA scaled dot-product attention via AURA."""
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
    """CPU FlashAttention for MLA / asymmetric head dims (qk_dim != v_dim) via AURA."""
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
    """Bind an nn.Linear's forward() to run AURA quantized GEMV on CPU (preserving input device & dtype)."""
    qtype = quant_type.upper()
    if qtype == "F32":
        w_f32 = packed.detach().to(device="cpu", dtype=torch.float32).contiguous()
        rows = int(out_features)
        cols = int(in_features)

        def _aura_f32_forward(x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            orig_dtype = x.dtype
            orig_device = x.device
            out = gemm_f32(x.reshape(-1, cols), w_f32)
            if getattr(module, "bias", None) is not None:
                out = out + module.bias.detach().to(device="cpu", dtype=torch.float32)
            res = out.reshape(*orig_shape[:-1], rows)
            if orig_device.type != "cpu" or orig_dtype != torch.float32:
                return res.to(device=orig_device, dtype=orig_dtype)
            return res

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
        orig_device = x.device
        x2d = x.reshape(-1, cols)
        out = gemv_fn(packed_cpu, x2d, rows=rows, cols=cols)
        if getattr(module, "bias", None) is not None:
            out = out + module.bias.detach().to(device="cpu", dtype=torch.float32)
        res = out.reshape(*orig_shape[:-1], rows)
        if orig_device.type != "cpu" or orig_dtype != torch.float32:
            return res.to(device=orig_device, dtype=orig_dtype)
        return res

    module._aura_packed = packed_cpu
    module._aura_qtype = qtype
    module.forward = _aura_linear_forward


# ---------------------------------------------------------------------------
# AURA v2.1.0: Ling-3.0 / MimiCat V1 INT4 Linear, Grouped MoE & Streaming LoRA
# ---------------------------------------------------------------------------

def _prep_host_int4(w_packed: torch.Tensor, w_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wp = w_packed if (w_packed.device.type == "cpu" and w_packed.dtype == torch.int32 and w_packed.is_contiguous()) \
        else w_packed.detach().to(device="cpu", dtype=torch.int32).contiguous()
    ws = w_scale if (w_scale.device.type == "cpu" and w_scale.dtype == torch.bfloat16 and w_scale.is_contiguous()) \
        else w_scale.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return wp, ws


def dequant_pack_int4(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    group_size: int = 32,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize compressed-tensors pack-quantized INT4 [rows, cols//8] + BF16 scales via AURA."""
    lib = _load()
    if not hasattr(lib, "aura_dequant_pack_int4_bf16_f32"):
        raise NotImplementedError("Loaded libaura lacks aura_dequant_pack_int4_bf16_f32 (requires AURA >= 2.1.0)")
    wp, ws = _prep_host_int4(w_packed, w_scale)
    lead = wp.shape[:-1]
    cols = int(wp.shape[-1]) * 8
    rows = int(wp.numel() // wp.shape[-1])
    out = torch.empty((*lead, cols), dtype=torch.float32, device="cpu")
    rc = int(
        lib.aura_dequant_pack_int4_bf16_f32(
            ctypes.c_void_p(wp.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            rows,
            cols,
            int(group_size),
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_dequant_pack_int4_bf16_f32 failed with code {rc}")
    if w_packed.device.type != "cpu" or dtype != torch.float32:
        return out.to(device=w_packed.device, dtype=dtype)
    return out


def ling3_int4_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    group_size: int = 32,
    trans_w: bool = False,
) -> torch.Tensor:
    """Fused pack-quantized INT4 linear: Y = X @ W^T (trans_w=False) or X @ W (trans_w=True)."""
    lib = _load()
    if not hasattr(lib, "aura_gemm_pack_int4_bf16_f32"):
        raise NotImplementedError("Loaded libaura lacks aura_gemm_pack_int4_bf16_f32 (requires AURA >= 2.1.0)")
    wp, ws = _prep_host_int4(w_packed, w_scale)
    orig_shape = x.shape
    orig_device = x.device
    orig_dtype = x.dtype
    n_out = int(wp.shape[0])
    k_in = int(wp.shape[1]) * 8
    in_dim = n_out if trans_w else k_in
    out_dim = k_in if trans_w else n_out
    x2d = x.detach().reshape(-1, in_dim)
    if x2d.device.type != "cpu" or x2d.dtype != torch.float32 or not x2d.is_contiguous():
        x2d = x2d.to(device="cpu", dtype=torch.float32).contiguous()
    m = int(x2d.shape[0])
    out = torch.empty((m, out_dim), dtype=torch.float32, device="cpu")
    rc = int(
        lib.aura_gemm_pack_int4_bf16_f32(
            ctypes.c_void_p(wp.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()),
            ctypes.c_void_p(x2d.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            m,
            n_out,
            k_in,
            int(group_size),
            1 if trans_w else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_gemm_pack_int4_bf16_f32 failed with code {rc}")
    res = out.reshape(*orig_shape[:-1], out_dim)
    if orig_device.type != "cpu" or orig_dtype != torch.float32:
        return res.to(device=orig_device, dtype=orig_dtype)
    return res


def ling3_int4_moe(
    x: torch.Tensor,
    gu_packed: torch.Tensor,
    gu_scale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    group_size: int = 32,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Execute host-resident Ling-3.0 / MimiCat V1 INT4 Grouped MoE in-situ via AURA (returns fp32 on x.device)."""
    lib = _load()
    if not hasattr(lib, "aura_moe_ling3_int4_grouped_f32"):
        raise NotImplementedError("Loaded libaura lacks aura_moe_ling3_int4_grouped_f32 (requires AURA >= 2.1.0)")
    gup, gus = _prep_host_int4(gu_packed, gu_scale)
    dp, ds = _prep_host_int4(down_packed, down_scale)
    orig_device = x.device
    t_tokens, d_hidden = int(x.shape[0]), int(x.shape[1])
    n_experts = int(gup.shape[0])
    inter_size = int(gup.shape[1]) // 2
    k_top = int(topk_idx.shape[1])

    xc = x.detach()
    if xc.device.type != "cpu" or xc.dtype != torch.float32 or not xc.is_contiguous():
        xc = xc.to(device="cpu", dtype=torch.float32).contiguous()
    ic = topk_idx.detach()
    if ic.device.type != "cpu" or ic.dtype != torch.int32 or not ic.is_contiguous():
        ic = ic.to(device="cpu", dtype=torch.int32).contiguous()
    wc = topk_weights.detach()
    if wc.device.type != "cpu" or wc.dtype != torch.float32 or not wc.is_contiguous():
        wc = wc.to(device="cpu", dtype=torch.float32).contiguous()

    out = torch.empty((t_tokens, d_hidden), dtype=torch.float32, device="cpu")
    lim = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0.0) else 0.0
    rc = int(
        lib.aura_moe_ling3_int4_grouped_f32(
            ctypes.c_void_p(gup.data_ptr()),
            ctypes.c_void_p(gus.data_ptr()),
            ctypes.c_void_p(dp.data_ptr()),
            ctypes.c_void_p(ds.data_ptr()),
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(ic.data_ptr()),
            ctypes.c_void_p(wc.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            t_tokens,
            d_hidden,
            inter_size,
            n_experts,
            k_top,
            int(group_size),
            ctypes.c_float(lim),
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_moe_ling3_int4_grouped_f32 failed with code {rc}")
    return out.to(device=orig_device) if orig_device.type != "cpu" else out


class _AuraLing3Int4MoEAutograd(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        gu_packed: torch.Tensor,
        gu_scale: torch.Tensor,
        down_packed: torch.Tensor,
        down_scale: torch.Tensor,
        topk_idx: torch.Tensor,
        group_size: int,
        swiglu_limit: float | None,
    ) -> torch.Tensor:
        gup, gus = _prep_host_int4(gu_packed, gu_scale)
        dp, ds = _prep_host_int4(down_packed, down_scale)
        xc = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        ic = topk_idx.detach().to(device="cpu", dtype=torch.int32).contiguous()
        wc = topk_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()

        ctx.save_for_backward(xc, ic, wc)
        ctx.weights = (gup, gus, dp, ds)
        ctx.group_size = int(group_size)
        ctx.swiglu_limit = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0.0) else 0.0
        ctx.x_meta = (x.device, x.dtype)
        ctx.w_meta = (topk_weights.device, topk_weights.dtype)

        out = ling3_int4_moe(
            xc, gup, gus, dp, ds, ic, wc, group_size=group_size, swiglu_limit=swiglu_limit
        )
        return out.to(device=x.device) if x.device.type != "cpu" else out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        lib = _load()
        xc, ic, wc = ctx.saved_tensors
        gup, gus, dp, ds = ctx.weights
        x_dev, x_dtype = ctx.x_meta
        w_dev, w_dtype = ctx.w_meta

        dy = grad_out.detach()
        if dy.device.type != "cpu" or dy.dtype != torch.float32 or not dy.is_contiguous():
            dy = dy.to(device="cpu", dtype=torch.float32).contiguous()

        t_tokens, d_hidden = int(xc.shape[0]), int(xc.shape[1])
        n_experts = int(gup.shape[0])
        inter_size = int(gup.shape[1]) // 2
        k_top = int(ic.shape[1])

        need_dw = bool(ctx.needs_input_grad[1])
        dx_cpu = torch.empty((t_tokens, d_hidden), dtype=torch.float32, device="cpu")
        dw_cpu = torch.empty((t_tokens, k_top), dtype=torch.float32, device="cpu") if need_dw else None

        rc = int(
            lib.aura_moe_ling3_int4_bwd_dx_f32(
                ctypes.c_void_p(gup.data_ptr()),
                ctypes.c_void_p(gus.data_ptr()),
                ctypes.c_void_p(dp.data_ptr()),
                ctypes.c_void_p(ds.data_ptr()),
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(dy.data_ptr()),
                ctypes.c_void_p(ic.data_ptr()),
                ctypes.c_void_p(wc.data_ptr()),
                ctypes.c_void_p(dx_cpu.data_ptr()),
                ctypes.c_void_p(dw_cpu.data_ptr()) if dw_cpu is not None else None,
                t_tokens,
                d_hidden,
                inter_size,
                n_experts,
                k_top,
                int(ctx.group_size),
                ctypes.c_float(ctx.swiglu_limit),
            )
        )
        if rc != 0:
            raise RuntimeError(f"aura_moe_ling3_int4_bwd_dx_f32 failed with code {rc}")

        dx = dx_cpu.to(device=x_dev, dtype=x_dtype) if ctx.needs_input_grad[0] else None
        dw = dw_cpu.to(device=w_dev, dtype=w_dtype) if (need_dw and dw_cpu is not None) else None
        return dx, dw, None, None, None, None, None, None, None


def ling3_int4_moe_autograd(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    gu_packed: torch.Tensor,
    gu_scale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    *,
    group_size: int = 32,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Differentiable host-resident INT4 Grouped MoE (computes exact dx & dwts without BF16 weight materialization)."""
    return _AuraLing3Int4MoEAutograd.apply(
        x,
        topk_weights,
        gu_packed,
        gu_scale,
        down_packed,
        down_scale,
        topk_idx,
        int(group_size),
        swiglu_limit,
    )


def adamw_step_f32(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    *,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    step: int = 1,
    grad_scale: float = 1.0,
) -> bool:
    """Run single-pass AVX-512 / OpenMP AdamW update in-place on contiguous CPU FP32 tensors."""
    if not available():
        return False
    lib = _load()
    if not hasattr(lib, "aura_opt_adamw_step_f32"):
        return False
    for t in (param, grad, exp_avg, exp_avg_sq):
        if t.device.type != "cpu" or t.dtype != torch.float32 or not t.is_contiguous():
            return False
    n = param.numel()
    if n == 0 or grad.numel() != n or exp_avg.numel() != n or exp_avg_sq.numel() != n:
        return False
    rc = int(
        lib.aura_opt_adamw_step_f32(
            ctypes.c_void_p(param.data_ptr()),
            ctypes.c_void_p(grad.data_ptr()),
            ctypes.c_void_p(exp_avg.data_ptr()),
            ctypes.c_void_p(exp_avg_sq.data_ptr()),
            ctypes.c_size_t(n),
            ctypes.c_float(float(lr)),
            ctypes.c_float(float(betas[0])),
            ctypes.c_float(float(betas[1])),
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(weight_decay)),
            ctypes.c_int(int(step)),
            ctypes.c_float(float(grad_scale)),
        )
    )
    return rc == 0




# ---------------------------------------------------------------------------
# AURA v2.2.0: DeepGEMM Two-Level VNNI Promotion & Grouped MoE Wrappers
# ---------------------------------------------------------------------------

def deepgemm_int4_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    group_size: int = 32,
) -> torch.Tensor:
    """DeepGEMM two-level promoted INT4 linear (1xG INT8 activation quant + VNNI inner + FP32 outer)."""
    lib = _load()
    if not hasattr(lib, "aura_deepgemm_pack_int4_f32"):
        return ling3_int4_linear(x, w_packed, w_scale, group_size=group_size, trans_w=False)
    wp, ws = _prep_host_int4(w_packed, w_scale)
    orig_shape, orig_dev, orig_dt = x.shape, x.device, x.dtype
    n_out = int(wp.shape[0])
    k_in = int(wp.shape[1]) * 8
    x2d = x.detach().reshape(-1, k_in)
    if x2d.device.type != "cpu" or x2d.dtype != torch.float32 or not x2d.is_contiguous():
        x2d = x2d.to(device="cpu", dtype=torch.float32).contiguous()
    m = int(x2d.shape[0])
    out = torch.empty((m, n_out), dtype=torch.float32, device="cpu")
    rc = int(
        lib.aura_deepgemm_pack_int4_f32(
            ctypes.c_void_p(wp.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()),
            ctypes.c_void_p(x2d.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            m, n_out, k_in, int(group_size),
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_deepgemm_pack_int4_f32 failed with code {rc}")
    res = out.reshape(*orig_shape[:-1], n_out)
    return res.to(device=orig_dev, dtype=orig_dt) if (orig_dev.type != "cpu" or orig_dt != torch.float32) else res


def deepgemm_m_grouped_contiguous_int4(
    x_contig: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    group_size: int = 32,
) -> torch.Tensor:
    """DeepGEMM M-axis contiguous grouped INT4 GEMM for MoE prefill & training."""
    lib = _load()
    if not hasattr(lib, "aura_deepgemm_m_grouped_contiguous_int4_f32"):
        raise NotImplementedError("Requires AURA >= 2.2.0")
    wp, ws = _prep_host_int4(w_packed, w_scale)
    orig_dev, orig_dt = x_contig.device, x_contig.dtype
    xc = x_contig.detach().to(device="cpu", dtype=torch.float32).contiguous()
    offs = expert_offsets.detach().to(device="cpu", dtype=torch.int32).contiguous()
    n_experts, n_out, k8 = int(wp.shape[0]), int(wp.shape[1]), int(wp.shape[2])
    total_m = int(offs[n_experts].item())
    out = torch.empty((total_m, n_out), dtype=torch.float32, device="cpu")
    rc = int(
        lib.aura_deepgemm_m_grouped_contiguous_int4_f32(
            ctypes.c_void_p(wp.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()),
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(offs.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            n_experts, n_out, k8 * 8, int(group_size),
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_deepgemm_m_grouped_contiguous_int4_f32 failed: {rc}")
    return out.to(device=orig_dev, dtype=orig_dt) if (orig_dev.type != "cpu" or orig_dt != torch.float32) else out


def deepgemm_m_grouped_masked_int4(
    x_masked: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    masked_m: torch.Tensor,
    *,
    group_size: int = 32,
) -> torch.Tensor:
    """DeepGEMM M-axis masked grouped INT4 GEMM for zero-sync MoE decode."""
    lib = _load()
    if not hasattr(lib, "aura_deepgemm_m_grouped_masked_int4_f32"):
        raise NotImplementedError("Requires AURA >= 2.2.0")
    wp, ws = _prep_host_int4(w_packed, w_scale)
    orig_dev, orig_dt = x_masked.device, x_masked.dtype
    xm = x_masked.detach().to(device="cpu", dtype=torch.float32).contiguous()
    mm = masked_m.detach().to(device="cpu", dtype=torch.int32).contiguous()
    n_experts, max_m, k_in = int(xm.shape[0]), int(xm.shape[1]), int(xm.shape[2])
    n_out = int(wp.shape[1])
    out = torch.zeros((n_experts, max_m, n_out), dtype=torch.float32, device="cpu")
    rc = int(
        lib.aura_deepgemm_m_grouped_masked_int4_f32(
            ctypes.c_void_p(wp.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()),
            ctypes.c_void_p(xm.data_ptr()),
            ctypes.c_void_p(mm.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            n_experts, max_m, n_out, k_in, int(group_size),
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_deepgemm_m_grouped_masked_int4_f32 failed: {rc}")
    return out.to(device=orig_dev, dtype=orig_dt) if (orig_dev.type != "cpu" or orig_dt != torch.float32) else out


def deepgemm_k_grouped_tn(
    a_contig: torch.Tensor,
    b_contig: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """DeepGEMM K-axis grouped TN GEMM for per-expert LoRA weight backward (dW = A^T @ B per expert)."""
    lib = _load()
    if not hasattr(lib, "aura_deepgemm_k_grouped_tn_f32"):
        raise NotImplementedError("Requires AURA >= 2.2.0")
    ac = a_contig.detach().to(device="cpu", dtype=torch.float32).contiguous()
    bc = b_contig.detach().to(device="cpu", dtype=torch.float32).contiguous()
    offs = expert_offsets.detach().to(device="cpu", dtype=torch.int32).contiguous()
    n_experts = int(offs.numel()) - 1
    m_out, n_out = int(ac.shape[1]), int(bc.shape[1])
    out = torch.zeros((n_experts, m_out, n_out), dtype=torch.float32, device="cpu")
    rc = int(
        lib.aura_deepgemm_k_grouped_tn_f32(
            ctypes.c_void_p(ac.data_ptr()),
            ctypes.c_void_p(bc.data_ptr()),
            ctypes.c_void_p(offs.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            n_experts, m_out, n_out,
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_deepgemm_k_grouped_tn_f32 failed: {rc}")
    return out.to(device=a_contig.device) if a_contig.device.type != "cpu" else out


def deepgemm_ling3_moe(
    x: torch.Tensor,
    gu_packed: torch.Tensor,
    gu_scale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    group_size: int = 32,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Fused DeepGEMM Two-Level VNNI Ling-3.0 / MimiCat V1 INT4 Grouped MoE (once-per-token quant)."""
    lib = _load()
    if not hasattr(lib, "aura_deepgemm_moe_ling3_int4_f32"):
        return ling3_int4_moe(
            x, gu_packed, gu_scale, down_packed, down_scale, topk_idx, topk_weights,
            group_size=group_size, swiglu_limit=swiglu_limit,
        )
    gup, gus = _prep_host_int4(gu_packed, gu_scale)
    dp, ds = _prep_host_int4(down_packed, down_scale)
    orig_dev = x.device
    t_toks, d_hid = int(x.shape[0]), int(x.shape[1])
    n_exp = int(gup.shape[0])
    inter = int(gup.shape[1]) // 2
    k_top = int(topk_idx.shape[1])

    xc = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
    ic = topk_idx.detach().to(device="cpu", dtype=torch.int32).contiguous()
    wc = topk_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()

    out = torch.empty((t_toks, d_hid), dtype=torch.float32, device="cpu")
    lim = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0.0) else 0.0
    rc = int(
        lib.aura_deepgemm_moe_ling3_int4_f32(
            ctypes.c_void_p(gup.data_ptr()),
            ctypes.c_void_p(gus.data_ptr()),
            ctypes.c_void_p(dp.data_ptr()),
            ctypes.c_void_p(ds.data_ptr()),
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(ic.data_ptr()),
            ctypes.c_void_p(wc.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            t_toks, d_hid, inter, n_exp, k_top, int(group_size), ctypes.c_float(lim),
        )
    )
    if rc != 0:
        raise RuntimeError(f"aura_deepgemm_moe_ling3_int4_f32 failed: {rc}")
    return out.to(device=orig_dev) if orig_dev.type != "cpu" else out


__all__ = [
    "deepgemm_int4_linear",
    "deepgemm_k_grouped_tn",
    "deepgemm_ling3_moe",
    "deepgemm_m_grouped_contiguous_int4",
    "deepgemm_m_grouped_masked_int4",
    "has_deepgemm",
    "adamw_step_f32",
    "available",
    "bind_linear",
    "dequant_pack_int4",
    "dequantize",
    "fused_expert_chunk",
    "gemm_f32",
    "gemv_q4_k",
    "gemv_q8_0",
    "has_ling3_int4",
    "info",
    "ling3_int4_linear",
    "ling3_int4_moe",
    "ling3_int4_moe_autograd",
    "quantize_q8_0",
    "sdpa",
    "sdpa_mla",
    "set_num_threads",
]
