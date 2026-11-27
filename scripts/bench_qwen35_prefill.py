"""Prefill time of the fast Qwen3.5 path for several prompt lengths (+ fp16 range check).

    python scripts/bench_qwen35_prefill.py MODEL.gguf [--lens 32 512 2048 6000] [--no-mtp]
"""

from __future__ import annotations

import argparse
import subprocess
import time

import torch
import torch.nn.functional as F

from deepinfer.qwen35.fast import FastQwen35, SamplingParams


def temp() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def cool(limit: int = 76) -> None:
    while True:
        t = int(temp().split(",")[0])
        if t <= limit:
            return
        time.sleep(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--lens", type=int, nargs="+", default=[32, 512, 2048, 6000])
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--ctx", type=int, default=8192)
    args = ap.parse_args()
    rt = FastQwen35(args.model, max_ctx=args.ctx, verbose=False)
    rt.capture()
    rt.sampler.set(0.0, 1, 1.0, 0.0, 1)
    peaks: dict[int, float] = {}
    orig = rt._prefill_mlp

    def mlp_probe(layer, x):
        h2 = rt._rms16(x, layer.post_norm, float(rt.cfg.rms_eps))
        g = F.linear(h2, rt._dq(layer.gate)).float()
        u = F.linear(h2, rt._dq(layer.up)).float()
        a = F.silu(g) * u
        peaks[layer.idx] = max(peaks.get(layer.idx, 0.0), float(a.abs().max()))
        x += F.linear(a.half(), rt._dq(layer.down)).float()

    gen = torch.Generator().manual_seed(0)
    for n in args.lens:
        ids = torch.randint(1000, 150000, (n,), generator=gen).tolist()
        for probe in (False, True):
            rt._prefill_mlp = mlp_probe if probe else orig
            cool()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rt.prefill(ids, mtp=not args.no_mtp)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if not probe:
                print(f"prefill {n:5d} tok: {dt * 1000:8.1f} ms = {n / dt:7.1f} tok/s  [{temp()}]", flush=True)
    rt._prefill_mlp = orig
    worst = sorted(peaks.items(), key=lambda kv: -kv[1])[:5]
    print("largest |silu(g)*u| per layer (fp16 max 65504):", [(k, round(v, 1)) for k, v in worst])


if __name__ == "__main__":
    main()
