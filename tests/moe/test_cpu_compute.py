"""Tests for DeepInfer-ECS CPU compute support (pure CPU mode, hybrid CPU+GPU CLI flags, AVX2/OpenMP helpers)."""

from __future__ import annotations

import pytest

from deepinfer.cli.main import build_parser
from deepinfer.moe import cpu_avx2


def test_cli_exposes_cpu_compute_flags() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "server",
        "--device", "cpu",
        "--cpu-experts", "2",
        "--cpu-moe-layers", "4",
        "--cpu-threads", "8",
    ])
    assert args.device == "cpu"
    assert args.cpu_experts == 2
    assert args.cpu_moe_layers == 4
    assert args.cpu_threads == 8

    default_args = parser.parse_args(["cli"])
    assert default_args.device == "auto"
    assert default_args.cpu_experts == 0
    assert default_args.cpu_moe_layers == 0
    assert default_args.cpu_threads >= 1


def test_cpu_info_and_thread_setting() -> None:
    torch = pytest.importorskip("torch")
    info = cpu_avx2.cpu_info()
    assert info["logical_cores"] >= 1
    assert isinstance(info["avx2_kernel_ready"], bool)
    prev = torch.get_num_threads()
    try:
        n = cpu_avx2.set_num_threads(2)
        assert n == 2
        assert torch.get_num_threads() == 2
    finally:
        cpu_avx2.set_num_threads(prev)
