"""Unified hardware Platform abstraction (inspired by deepseek-ai/DeepInfer platform.py).

Decouples model/scheduler code from backend hardware via ``DEEPINFER_ACCELERATOR``:
  - ``cuda``     : NVIDIA GPU (SM86 / SM100) + Triton/CuPy + optional AURA CPU offload
  - ``cpu_aura`` : Pure CPU multi-ISA via AURA ``libaura.so`` + ``init.ae`` control plane
  - ``ascend``   : Huawei Ascend NPU (CANN/HCCL) hook
  - ``musa``     : Moore Threads MUSA GPU hook
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PlatformInfo:
    accelerator: str
    device_name: str
    aura_isa: str
    aether_ctrl_version: str
    supports_cuda_graph: bool


def current_platform() -> PlatformInfo:
    req = os.environ.get("DEEPINFER_ACCELERATOR", "auto").strip().lower()
    aura_isa = ""
    try:
        from deepinfer.moe import aura_backend

        if aura_backend.available():
            aura_isa = str(aura_backend.info().get("isa_name", ""))
    except Exception:  # noqa: BLE001
        pass

    ctrl_ver = ""
    try:
        from deepinfer.moe import aether_ctrl

        if aether_ctrl.available():
            ctrl_ver = aether_ctrl.version()
    except Exception:  # noqa: BLE001
        pass

    if req == "auto":
        if torch.cuda.is_available():
            req = "cuda"
        else:
            req = "cpu_aura" if aura_isa else "cpu"

    if req == "cuda" and torch.cuda.is_available():
        return PlatformInfo(
            accelerator="cuda",
            device_name=torch.cuda.get_device_name(0),
            aura_isa=aura_isa,
            aether_ctrl_version=ctrl_ver,
            supports_cuda_graph=True,
        )
    if req == "ascend":
        return PlatformInfo(
            accelerator="ascend",
            device_name="Ascend NPU",
            aura_isa=aura_isa,
            aether_ctrl_version=ctrl_ver,
            supports_cuda_graph=False,
        )
    if req == "musa":
        return PlatformInfo(
            accelerator="musa",
            device_name="MUSA GPU",
            aura_isa=aura_isa,
            aether_ctrl_version=ctrl_ver,
            supports_cuda_graph=False,
        )
    return PlatformInfo(
        accelerator="cpu_aura" if aura_isa else "cpu",
        device_name=f"CPU ({aura_isa or 'scalar'})",
        aura_isa=aura_isa,
        aether_ctrl_version=ctrl_ver,
        supports_cuda_graph=False,
    )


__all__ = ["PlatformInfo", "current_platform"]
