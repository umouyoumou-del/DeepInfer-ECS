"""Batched delta-net step kernels on the A2: bgdn_step vs a candidate, bit-identical outputs and time (9B shapes)."""

from __future__ import annotations

import sys

import numpy as np
import torch

from deepinfer.qwen35 import batch_kernels as BK
from deepinfer.qwen35 import kernels as K

NK, NV = 16, 32
C, KV = 256 * NK + 128 * NV, 128 * NV


def main() -> None:
    cand = sys.argv[1] if len(sys.argv) > 1 else "bgdn_step2"
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    g = torch.Generator(device="cuda").manual_seed(3)
    r = lambda *s, scale=1.0: torch.randn(*s, device="cuda", generator=g) * scale  # noqa: E731
    qkv, z = r(B, C), r(B, KV)
    braw, araw = r(B, NV), r(B, NV)
    convw = r(C, 4, scale=0.3)
    ssm_a, dt_bias, norm_w = -r(NV).abs(), r(NV, scale=0.5), r(128, scale=0.2) + 1
    S0 = r(B, NV, 128, 128, scale=0.05)
    conv0 = r(2, B, 3, C)
    ctl = torch.tensor([5, 0, 0, 0], dtype=torch.int32, device="cuda")
    res = {}
    for name in ("bgdn_step", cand):
        S = S0.clone()
        conv = conv0.clone()
        out = torch.zeros(B, KV, device="cuda")
        args = lambda: (K.ptr(qkv), K.ptr(z), K.ptr(braw), K.ptr(araw), K.ptr(convw), K.ptr(ssm_a),  # noqa: E731
                        K.ptr(dt_bias), K.ptr(norm_w), np.float32(1e-6), K.ptr(S), K.ptr(conv), K.ptr(ctl),
                        np.int32(NK), np.int32(B), K.ptr(out))
        BK.launch(name, (NV, B), 128, args())
        torch.cuda.synchronize()
        res[name] = (S.clone(), conv.clone(), out.clone())
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            BK.launch(name, (NV, B), 128, args())
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 20
        f = BK.module().get_function(name)
        gb = 2 * B * NV * 128 * 128 * 4 / 1e9
        print(f"{name:<12} B={B}: {ms:.3f} ms  {gb / ms * 1e3:6.1f} GB/s of state (regs {f.num_regs}, "
              f"spill {f.local_size_bytes} B)", flush=True)
    a, b = res["bgdn_step"], res[cand]
    same = all(torch.equal(x, y) for x, y in zip(a, b))
    print("IDENTICAL", "PASS" if same else "FAIL", [bool(torch.equal(x, y)) for x, y in zip(a, b)], flush=True)


if __name__ == "__main__":
    main()
