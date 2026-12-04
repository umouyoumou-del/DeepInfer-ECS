"""Aether-compiled CPU Control Plane loader for DeepInfer-ECS.

Loads ``libaura_ctrl.so`` — compiled directly from ``AURA/init.ae`` via
``aether emit init.ae`` + ``go build -buildmode=c-shared`` — so DeepInfer-ECS's
CPU control plane (N-gram speculative drafting, prefix verification, adaptive
draft-length planning, Loop MoE early-exit halting, and Ling-3.0 / MimiCat V1
host-MoE & streaming LoRA chunk scheduling) genuinely executes ``init.ae``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Sequence

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LOAD_TRIED = False


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    if p := os.environ.get("AURA_CTRL_LIB_PATH"):
        paths.append(Path(p).expanduser())
    if d := os.environ.get("AURA_DIR"):
        paths.append(Path(d).expanduser() / "libaura_ctrl.so")
    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    parent = repo_root.parent
    paths.extend(
        [
            repo_root / "third_party" / "AURA" / "libaura_ctrl.so",
            parent / "aura_repo" / "libaura_ctrl.so",
            parent / "AURA" / "libaura_ctrl.so",
            Path("/root/aura_repo/libaura_ctrl.so"),
            Path("/opt/aura/libaura_ctrl.so"),
            Path.home() / "aura_repo" / "libaura_ctrl.so",
            Path.home() / "AURA" / "libaura_ctrl.so",
        ]
    )
    return paths


def _load() -> ctypes.CDLL:
    global _LIB, _LIB_PATH, _LOAD_TRIED
    if _LIB is not None:
        return _LIB
    if _LOAD_TRIED:
        raise RuntimeError("libaura_ctrl.so unavailable")
    _LOAD_TRIED = True
    for cand in _candidate_paths():
        if cand.exists():
            lib = ctypes.CDLL(str(cand))
            lib.aura_ctrl_version.restype = ctypes.c_char_p
            lib.aura_ctrl_ngram_propose.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.aura_ctrl_ngram_propose.restype = ctypes.c_int
            lib.aura_ctrl_match_prefix.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
            ]
            lib.aura_ctrl_match_prefix.restype = ctypes.c_int
            lib.aura_ctrl_should_halt.argtypes = [
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
            ]
            lib.aura_ctrl_should_halt.restype = ctypes.c_int
            lib.aura_ctrl_plan_spec_k.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_int,
            ]
            lib.aura_ctrl_plan_spec_k.restype = ctypes.c_int
            if hasattr(lib, "aura_ctrl_dspark_varlen_k"):
                lib.aura_ctrl_dspark_varlen_k.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_double,
                    ctypes.c_double,
                ]
                lib.aura_ctrl_dspark_varlen_k.restype = ctypes.c_int
            if hasattr(lib, "aura_ctrl_swa_replay_window"):
                lib.aura_ctrl_swa_replay_window.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.aura_ctrl_swa_replay_window.restype = ctypes.c_int
            if hasattr(lib, "aura_ctrl_ling3_prefer_host_moe"):
                lib.aura_ctrl_ling3_prefer_host_moe.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_double,
                    ctypes.c_int,
                ]
                lib.aura_ctrl_ling3_prefer_host_moe.restype = ctypes.c_int
            if hasattr(lib, "aura_ctrl_lora_stream_chunk_tokens"):
                lib.aura_ctrl_lora_stream_chunk_tokens.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.aura_ctrl_lora_stream_chunk_tokens.restype = ctypes.c_int
            if hasattr(lib, "aura_ctrl_deepgemm_select_block_n"):
                lib.aura_ctrl_deepgemm_select_block_n.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.aura_ctrl_deepgemm_select_block_n.restype = ctypes.c_int
            if hasattr(lib, "aura_ctrl_deepgemm_use_vnni_promo"):
                lib.aura_ctrl_deepgemm_use_vnni_promo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                lib.aura_ctrl_deepgemm_use_vnni_promo.restype = ctypes.c_int
            if hasattr(lib, "aura_ctrl_deepgemm_moe_layout"):
                lib.aura_ctrl_deepgemm_moe_layout.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                lib.aura_ctrl_deepgemm_moe_layout.restype = ctypes.c_int
            _LIB = lib
            _LIB_PATH = cand
            return lib
    raise FileNotFoundError("libaura_ctrl.so not found")


def available() -> bool:
    if os.environ.get("DEEPINFER_DISABLE_AETHER_CTRL", "").strip().lower() in ("1", "true", "yes"):
        return False
    try:
        _load()
        return True
    except Exception:  # noqa: BLE001
        return False


def version() -> str:
    lib = _load()
    raw = lib.aura_ctrl_version()
    return raw.decode("utf-8") if raw else ""


def lib_path() -> str:
    _load()
    return str(_LIB_PATH) if _LIB_PATH else ""


def ngram_propose(
    history: Sequence[int],
    max_len: int,
    *,
    n_min: int = 2,
    n_max: int = 5,
) -> list[int]:
    if max_len <= 0 or len(history) < n_min:
        return []
    lib = _load()
    h_len = len(history)
    h_arr = (ctypes.c_int32 * h_len)(*history)
    out_arr = (ctypes.c_int32 * max_len)()
    n = int(lib.aura_ctrl_ngram_propose(h_arr, h_len, int(max_len), int(n_min), int(n_max), out_arr))
    return [int(out_arr[i]) for i in range(n)]


def match_prefix(draft: Sequence[int], picks: Sequence[int]) -> int:
    if not draft or not picks:
        return 0
    lib = _load()
    d_arr = (ctypes.c_int32 * len(draft))(*draft)
    p_arr = (ctypes.c_int32 * len(picks))(*picks)
    return int(lib.aura_ctrl_match_prefix(d_arr, len(draft), p_arr, len(picks)))


def should_halt(halt_prob: float, loop_idx: int, max_loops: int, threshold: float) -> bool:
    lib = _load()
    return int(lib.aura_ctrl_should_halt(float(halt_prob), int(loop_idx), int(max_loops), float(threshold))) != 0


def plan_spec_k(
    remaining: int,
    spec_draft_max: int,
    acceptance_ewma: float,
    is_greedy: bool,
) -> int:
    lib = _load()
    return int(
        lib.aura_ctrl_plan_spec_k(
            int(remaining),
            int(spec_draft_max),
            float(acceptance_ewma),
            1 if is_greedy else 0,
        )
    )


def dspark_varlen_k(
    confidences: Sequence[float],
    max_k: int,
    *,
    min_cum_conf: float = 0.25,
    min_step_conf: float = 0.45,
) -> int:
    """DSpark confidence-scheduled varlen verification length (compiled from init.ae)."""
    if not confidences or max_k <= 0:
        return 0
    lib = _load()
    if hasattr(lib, "aura_ctrl_dspark_varlen_k"):
        n = len(confidences)
        c_arr = (ctypes.c_double * n)(*(float(v) for v in confidences))
        return int(
            lib.aura_ctrl_dspark_varlen_k(
                c_arr, n, int(max_k), float(min_cum_conf), float(min_step_conf)
            )
        )
    cum = 1.0
    k = 0
    for c in confidences[:max_k]:
        if c < min_step_conf:
            break
        cum *= float(c)
        if cum < min_cum_conf:
            break
        k += 1
    return k


def swa_replay_window(prompt_len: int, *, keep_tokens: int = 140, compact: bool = True) -> int:
    """SWA bounded suffix replay window compiled from init.ae."""
    if prompt_len <= 0:
        return 0
    lib = _load()
    if hasattr(lib, "aura_ctrl_swa_replay_window"):
        return int(
            lib.aura_ctrl_swa_replay_window(
                int(prompt_len), int(keep_tokens), 1 if compact else 0
            )
        )
    if not compact or keep_tokens <= 0 or prompt_len <= keep_tokens:
        return int(prompt_len)
    return int(keep_tokens)


def ling3_prefer_host_moe(
    n_tokens: int,
    *,
    layer_bytes_mb: int = 1433,
    pcie_gbps: float = 16.0,
    cpu_threads: int = 8,
) -> bool:
    """Decide whether a host-resident INT4 MoE layer executes faster on host AURA vs PCIe copy."""
    if available():
        lib = _load()
        if hasattr(lib, "aura_ctrl_ling3_prefer_host_moe"):
            return (
                int(
                    lib.aura_ctrl_ling3_prefer_host_moe(
                        int(n_tokens), int(layer_bytes_mb), float(pcie_gbps), int(cpu_threads)
                    )
                )
                != 0
            )
    return n_tokens <= 64


def lora_stream_chunk_tokens(seq_len: int, *, vram_free_mb: int = 4096, hidden_size: int = 2048) -> int:
    """Size the token chunk for streaming LoRA / CE backward within available VRAM."""
    if available():
        lib = _load()
        if hasattr(lib, "aura_ctrl_lora_stream_chunk_tokens"):
            return int(
                lib.aura_ctrl_lora_stream_chunk_tokens(
                    int(seq_len), int(vram_free_mb), int(hidden_size)
                )
            )
    return max(128, min(int(seq_len), 2048))




def deepgemm_select_block_n(n_out: int, *, n_threads: int = 8) -> int:
    if available():
        lib = _load()
        if hasattr(lib, "aura_ctrl_deepgemm_select_block_n"):
            return int(lib.aura_ctrl_deepgemm_select_block_n(int(n_out), int(n_threads)))
    return 64


def deepgemm_use_vnni_promo(isa_level: int, group_size: int = 32, k_dim: int = 2560) -> bool:
    if available():
        lib = _load()
        if hasattr(lib, "aura_ctrl_deepgemm_use_vnni_promo"):
            return int(lib.aura_ctrl_deepgemm_use_vnni_promo(int(isa_level), int(group_size), int(k_dim))) != 0
    return isa_level >= 6 and group_size >= 32 and (group_size % 32 == 0)


def deepgemm_moe_layout(n_tokens: int, n_experts: int = 512, *, is_graph_decode: bool = False) -> int:
    if available():
        lib = _load()
        if hasattr(lib, "aura_ctrl_deepgemm_moe_layout"):
            return int(lib.aura_ctrl_deepgemm_moe_layout(int(n_tokens), int(n_experts), 1 if is_graph_decode else 0))
    return 0 if (is_graph_decode or n_tokens <= 2) else 1


__all__ = [
    "deepgemm_moe_layout",
    "deepgemm_select_block_n",
    "deepgemm_use_vnni_promo",
    "available",
    "dspark_varlen_k",
    "lib_path",
    "ling3_prefer_host_moe",
    "lora_stream_chunk_tokens",
    "match_prefix",
    "ngram_propose",
    "plan_spec_k",
    "should_halt",
    "swa_replay_window",
    "version",
]
