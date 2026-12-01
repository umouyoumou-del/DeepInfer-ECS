"""Runtime-built AVX2 dequantizer for CPU-offloaded packed experts.

The shared library is compiled once from ``cpu_avx2_packed.cpp`` using the
MinGW g++ available on this machine.  Q8_0 uses explicit AVX2 int8->float
conversion; Q4_K/Q5_0 use the same block layouts as the GPU/PyTorch reference
and are compiled with ``-mavx2 -mfma`` so the scalar decode loops auto-vectorize.
If no compiler is available the caller can fall back to PyTorch CPU dequant.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch

_SOURCE = Path(__file__).with_name("cpu_avx2_packed.cpp")
_GEMV_SOURCE = Path(__file__).with_name("cpu_avx2_gemv.cpp")
_SOURCES = (_SOURCE, _GEMV_SOURCE)
_LIB: Any = None
_LIB_PATH: Path | None = None
_FUNCTIONS: dict[str, Any] = {}

_BLOCK_BYTES = {"Q4_K": (256, 144), "Q5_0": (32, 22), "Q8_0": (32, 34)}


def _has_avx2_fma() -> bool:
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        return (" avx2" in cpuinfo or "\tavx2" in cpuinfo) and (" fma" in cpuinfo or "\tfma" in cpuinfo)
    except Exception:  # noqa: BLE001
        return os.name == "nt"


def _library_path() -> Path:
    isa = "avx2" if _has_avx2_fma() else "omp"
    digest = hashlib.sha1(
        isa.encode("ascii") + b"".join(source.read_bytes() for source in _SOURCES)
    ).hexdigest()[:10]
    suffix = ".dll" if os.name == "nt" else ".so"
    return Path(tempfile.gettempdir()) / f"deepinfer_cpu_{isa}_{digest}{suffix}"


def _compile() -> Path:
    compiler = os.environ.get("DEEPINFER_CPU_AVX2_COMPILER") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("g++ is unavailable; cannot build CPU AVX2 dequantizer")
    for source in _SOURCES:
        if not source.exists():
            raise RuntimeError(f"missing AVX2 source: {source}")
    target = _library_path()
    if target.exists() and target.stat().st_mtime >= max(
        source.stat().st_mtime for source in _SOURCES
    ):
        return target
    import platform

    arch_flags = ["-mavx2", "-mfma"] if _has_avx2_fma() else []
    command = [
        compiler,
        "-O3",
        "-fPIC",
        *arch_flags,
        "-std=c++17",
        "-shared",
        "-fopenmp",
        "-o",
        str(target),
        *(str(source) for source in _SOURCES),
    ]
    if os.name == "nt":
        command.insert(-1, "-static")
    else:
        command[-1:-1] = ["-static-libgcc", "-static-libstdc++"]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "CPU AVX2 compile failed: "
            + completed.stderr.decode("utf-8", "replace")[-2000:]
        )
    return target


def _load() -> Any:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB
    _LIB_PATH = _compile()
    _LIB = ctypes.CDLL(str(_LIB_PATH))
    for qtype, name in (
        ("Q4_K", "dp_dequant_q4_k"),
        ("Q5_0", "dp_dequant_q5_0"),
        ("Q8_0", "dp_dequant_q8_0"),
    ):
        function = getattr(_LIB, name)
        function.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        function.restype = None
        _FUNCTIONS[qtype] = function
    function = getattr(_LIB, "dp_gate_up_q4k")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    function.restype = None
    _FUNCTIONS["dp_gate_up_q4k"] = function
    for name in ("dp_down_q4k", "dp_down_q5_0", "dp_down_q8_0"):
        function = getattr(_LIB, name)
        function.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        function.restype = None
        _FUNCTIONS[name] = function
    return _LIB


def available() -> bool:
    try:
        from deepinfer.moe import aura_backend

        if aura_backend.available():
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        _load()
    except Exception:
        return False
    return True


def dequantize(
    packed: torch.Tensor,
    quant_type: str,
    *,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Dequantize packed CPU rows to FP32 using the AVX2 shared library."""

    qtype = quant_type.upper()
    if qtype not in _BLOCK_BYTES:
        raise NotImplementedError(f"AVX2 CPU dequant does not support {qtype}")
    if qtype in ("Q4_K", "Q8_0"):
        try:
            from deepinfer.moe import aura_backend

            if aura_backend.available():
                return aura_backend.dequantize(
                    packed,
                    qtype,
                    out_features=out_features,
                    in_features=in_features,
                )
        except Exception:  # noqa: BLE001
            pass
    _load()
    block_size, block_bytes = _BLOCK_BYTES[qtype]
    if in_features % block_size:
        raise ValueError(f"{qtype} in_features must be divisible by {block_size}")
    blocks = in_features // block_size
    expected = out_features * blocks * block_bytes
    if packed.numel() != expected:
        raise ValueError(
            f"{qtype} packed byte mismatch: got {packed.numel()}, expected {expected}"
        )
    packed_cpu = packed.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    output = torch.empty(
        (out_features, in_features), dtype=torch.float32, device="cpu"
    )
    _FUNCTIONS[qtype](
        ctypes.c_void_p(packed_cpu.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        int(out_features),
        int(blocks),
    )
    return output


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
    """Run packed AURA / AVX2 gate/up + down for one CPU cold expert."""

    if down_quant_type.upper() in ("Q4_K", "Q8_0"):
        try:
            from deepinfer.moe import aura_backend

            if aura_backend.available():
                return aura_backend.fused_expert_chunk(
                    gate,
                    up,
                    down,
                    x,
                    gate_rows=gate_rows,
                    gate_in_features=gate_in_features,
                    down_rows=down_rows,
                    down_in_features=down_in_features,
                    down_quant_type=down_quant_type,
                    tokens=tokens,
                )
        except Exception:  # noqa: BLE001
            pass
    _load()
    if gate_in_features % 256:
        raise ValueError("AVX2 gate/up expects a 256-aligned input")
    gate = gate.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    up = up.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    down = down.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    x = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tuple(x.shape) != (tokens, gate_in_features):
        raise ValueError("CPU fused input shape mismatch")
    activation = torch.empty(
        (tokens, gate_rows), dtype=torch.float32, device="cpu"
    )
    _FUNCTIONS["dp_gate_up_q4k"](
        ctypes.c_void_p(gate.data_ptr()),
        ctypes.c_void_p(up.data_ptr()),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(activation.data_ptr()),
        int(gate_rows),
        int(gate_in_features),
        int(tokens),
    )
    output = torch.empty(
        (tokens, down_rows), dtype=torch.float32, device="cpu"
    )
    down_name = {
        "Q4_K": "dp_down_q4k",
        "Q5_0": "dp_down_q5_0",
        "Q8_0": "dp_down_q8_0",
    }.get(down_quant_type.upper())
    if down_name is None:
        raise NotImplementedError(
            f"AVX2 fused down does not support {down_quant_type}"
        )
    _FUNCTIONS[down_name](
        ctypes.c_void_p(down.data_ptr()),
        ctypes.c_void_p(activation.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        int(down_rows),
        int(down_in_features),
        int(tokens),
    )
    return output


__all__ = ["available", "dequantize", "fused_expert_chunk"]


def set_num_threads(num_threads: int) -> int:
    """Configure OpenMP, AURA, and PyTorch CPU thread counts for CPU compute."""
    n = max(1, int(num_threads))
    os.environ["OMP_NUM_THREADS"] = str(n)
    torch.set_num_threads(n)
    try:
        from deepinfer.moe import aura_backend

        if aura_backend.available():
            aura_backend.set_num_threads(n)
    except Exception:  # noqa: BLE001
        pass
    return n


def cpu_info() -> dict[str, Any]:
    """Return host CPU compute capabilities (cores, architecture, AVX2/OpenMP kernel status)."""
    import platform

    cores = os.cpu_count() or 1
    avx2_flag = False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        avx2_flag = "avx2" in cpuinfo.lower()
    except Exception:  # noqa: BLE001
        avx2_flag = platform.machine().lower() in ("x86_64", "amd64")
    aura_ready = False
    aura_isa = ""
    aura_isas: list[str] = []
    try:
        from deepinfer.moe import aura_backend

        if aura_backend.available():
            ai = aura_backend.info()
            aura_ready = True
            aura_isa = str(ai.get("isa_name", ""))
            aura_isas = list(ai.get("supported_isas", []))
    except Exception:  # noqa: BLE001
        pass
    return {
        "machine": platform.machine(),
        "logical_cores": cores,
        "torch_threads": torch.get_num_threads(),
        "avx2_hw": avx2_flag,
        "compiler": os.environ.get("DEEPINFER_CPU_AVX2_COMPILER") or shutil.which("g++") or "",
        "avx2_kernel_ready": available(),
        "aura_available": aura_ready,
        "aura_isa": aura_isa,
        "aura_supported_isas": aura_isas,
        "backend": f"aura:{aura_isa}" if aura_ready else ("avx2" if avx2_flag else "omp"),
    }
