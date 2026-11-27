"""compressed-tensors ``pack-quantized`` int4 (symmetric, group-wise) used by Ling-3.0-flash-int4.

Layout of one ``[out, in]`` linear:

* ``weight_packed`` int32 ``[out, in // 8]``: element ``8 j + i`` of a row sits in bits ``4 i .. 4 i + 3`` of
  word ``j``, stored with a +8 offset (unsigned nibble ``u``, value ``u - 8``);
* ``weight_scale``  ``[out, in // group]`` (bf16): ``w = (u - 8) * scale``;
* ``weight_shape``  int ``[2]`` = ``(out, in)``.
"""

from __future__ import annotations

import torch

_SHIFTS = torch.arange(0, 32, 4, dtype=torch.int32)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """int32 ``[..., n // 8]`` -> int8 ``[..., n]`` in ``[-8, 7]``."""
    shifts = _SHIFTS.to(packed.device)
    u = (packed.unsqueeze(-1) >> shifts) & 0xF
    return (u.to(torch.int8) - 8).reshape(*packed.shape[:-1], packed.shape[-1] * 8)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 ``[..., n]`` in ``[-8, 7]`` -> int32 ``[..., n // 8]`` (inverse of :func:`unpack_int4`)."""
    if q.shape[-1] % 8:
        raise ValueError("last dim must be a multiple of 8")
    u = ((q.to(torch.int64) + 8) & 0xF).reshape(*q.shape[:-1], q.shape[-1] // 8, 8)
    word = (u << _SHIFTS.to(q.device, torch.int64)).sum(-1)          # < 2**32, exact in int64
    return torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)


def dequant_int4(packed: torch.Tensor, scale: torch.Tensor, group: int, dtype=torch.bfloat16) -> torch.Tensor:
    """Reference dequantisation -> ``[out, in]`` in ``dtype``."""
    q = unpack_int4(packed).to(torch.float32)
    out, n = q.shape[-2], q.shape[-1]
    q = q.view(*q.shape[:-1], n // group, group) * scale.to(torch.float32).unsqueeze(-1)
    return q.view(*q.shape[:-3], out, n).to(dtype)


def quantize_int4(w: torch.Tensor, group: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric min-max RTN (the compressed-tensors ``minmax`` observer): returns (packed int32, scale)."""
    out, n = w.shape[-2], w.shape[-1]
    wg = w.to(torch.float32).view(*w.shape[:-1], n // group, group)
    amax = wg.abs().amax(-1, keepdim=True)
    # compressed-tensors maps [-amax, amax] onto [-8, 7]; round with the stored (bf16) scale
    scale = (amax / 7.5).clamp_min(1e-8).to(torch.bfloat16)
    q = torch.clamp(torch.round(wg / scale.float()), -8, 7).to(torch.int8).view(*w.shape[:-1], n)
    return pack_int4(q), scale.squeeze(-1)
