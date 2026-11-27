"""Time the device sampler / draft argmax kernels in isolation.

    python scripts/bench_qwen35_sampler.py
"""

from __future__ import annotations

import time

import torch

from deepinfer.qwen35 import ops


def timeit(fn, reps=50) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e6


def main() -> None:
    V = 248320
    dev = "cuda"
    logits = torch.randn(2, V, device=dev) * 4
    ctl = torch.zeros(4, dtype=torch.int32, device=dev)
    ids = torch.zeros(4, dtype=torch.int64, device=dev)
    for nblk in (64, 128, 256):
        for k in (40, 64):
            s = ops.Sampler(V, 2, dev, nblk=nblk, k=k)
            s.set(0.4, 40, 0.95, 0.05, 1)
            for T in (1, 2):
                us = timeit(lambda: s(logits, T, ctl, ids))
                print(f"sampler nblk={nblk:3d} k={k} T={T}: {us:7.1f} us")
    acc = torch.zeros(1, dtype=torch.int32, device=dev)
    for nblk in (64, 128, 256):
        d = ops.ArgmaxDraft(V, 2, dev, nblk=nblk)
        print(f"draft argmax nblk={nblk}: {timeit(lambda: d(logits, 2, acc, ids)):7.1f} us")


if __name__ == "__main__":
    main()
