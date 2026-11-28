"""SM clock / power while the batched GEMM runs (and device copy bandwidth): is the A2 at 1 GHz under tensor load?"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bgemm_bench import random_raw  # noqa: E402

from deepinfer.qwen35 import batch_kernels as BK  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402

samples = []
stop = threading.Event()


def sampler() -> None:
    q = "clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active,utilization.gpu"
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        samples.append((round(time.perf_counter() - t_start, 2), out))
        time.sleep(0.4)


rng = np.random.default_rng(0)
gate = K.QTensor.from_raw(K.GGML_Q4_K, 12288, 4096, random_raw(K.GGML_Q4_K, 12288, 4096, rng))
up = K.QTensor.from_raw(K.GGML_Q4_K, 12288, 4096, random_raw(K.GGML_Q4_K, 12288, 4096, rng))
T = 64
x = torch.randn(T, 4096, device="cuda") * 0.5
xp = torch.empty(T, 4096, dtype=torch.float16, device="cuda")
BK.to_xp2(x, xp, T)
o1 = torch.zeros(T, 12288, device="cuda")
o2 = torch.zeros(T, 12288, device="cuda")
plan = BK.GemmPlan3([(gate, o1, False), (up, o2, False)], torch.device("cuda"))
for _ in range(3):
    plan(xp, T)
torch.cuda.synchronize()
t_start = time.perf_counter()
th = threading.Thread(target=sampler, daemon=True)
th.start()
time.sleep(1.5)                       # idle samples first
n = 0
t0 = time.perf_counter()
while time.perf_counter() - t0 < 8.0:
    for _ in range(50):
        plan(xp, T)
    torch.cuda.synchronize()
    n += 50
dt = time.perf_counter() - t0
flops = 2 * 2 * 12288 * 4096 * T * n
print(f"gate+up T={T}: {n} runs, {1000 * dt / n:.3f} ms each, {flops / dt / 1e12:.2f} TFLOPS", flush=True)
# device copy bandwidth (read + write), 512 MiB
a = torch.empty(128 * 2**20, dtype=torch.float32, device="cuda")
b = torch.empty_like(a)
b.copy_(a)
torch.cuda.synchronize()
t1 = time.perf_counter()
for _ in range(20):
    b.copy_(a)
torch.cuda.synchronize()
dc = time.perf_counter() - t1
print(f"copy: {2 * a.numel() * 4 * 20 / dc / 1e9:.1f} GB/s (read + write)", flush=True)
s = torch.empty(1, device="cuda")
t2 = time.perf_counter()
for _ in range(20):
    s = a.sum()
torch.cuda.synchronize()
dr = time.perf_counter() - t2
print(f"read: {a.numel() * 4 * 20 / dr / 1e9:.1f} GB/s", flush=True)
time.sleep(1.0)
stop.set()
th.join()
for t, line in samples:
    print(f"  t={t:6.2f}  {line}")
