"""A short target for Nsight Compute: one gate+up (Q4R) and one head-sized Q6R GEMM plan at T = 64, run 3x."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bgemm_bench import random_raw  # noqa: E402

from deepinfer.qwen35 import batch_kernels as BK  # noqa: E402
from deepinfer.qwen35 import kernels as K  # noqa: E402

cls = getattr(BK, sys.argv[1] if len(sys.argv) > 1 else "GemmPlan3")
rng = np.random.default_rng(0)
T = 64
gate = K.QTensor.from_raw(K.GGML_Q4_K, 12288, 4096, random_raw(K.GGML_Q4_K, 12288, 4096, rng))
up = K.QTensor.from_raw(K.GGML_Q4_K, 12288, 4096, random_raw(K.GGML_Q4_K, 12288, 4096, rng))
head = K.QTensor.from_raw(K.GGML_Q6_K, 24576, 4096, random_raw(K.GGML_Q6_K, 24576, 4096, rng))
x = torch.randn(T, 4096, device="cuda") * 0.5
xp = torch.empty(T, 4096, dtype=torch.float16, device="cuda")
BK.to_xp2(x, xp, T)
o1 = torch.zeros(T, 12288, device="cuda")
o2 = torch.zeros(T, 12288, device="cuda")
o3 = torch.zeros(T, 24576, device="cuda")
p1 = cls([(gate, o1, False), (up, o2, False)], torch.device("cuda"))
p2 = cls([(head, o3, False)], torch.device("cuda"), splits=1)
for _ in range(3):
    p1(xp, T)
    p2(xp, T)
torch.cuda.synchronize()
print("done", flush=True)
