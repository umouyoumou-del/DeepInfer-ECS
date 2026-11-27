"""Instruction throughput + clock sensitivity of the Qwen3.5 GEMV on the A2.

    python scripts/bench_qwen35_micro.py MODEL.gguf

Short runs only: the passively cooled A2 reaches its 86 C throttle within a few
minutes of continuous load, so every case waits until the card is <= 74 C.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import cupy as cp
import torch

from deepinfer.qwen35 import kernels as K

MICRO = r"""
extern "C" __global__ void op_dp4a(int* out, int n) {
  int a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b = blockIdx.x | 0x01010101;
  for (int i = 0; i < n; ++i) {
    asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(a0) : "r"(b), "r"(a1));
    asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(a1) : "r"(b), "r"(a2));
    asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(a2) : "r"(b), "r"(a3));
    asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(a3) : "r"(b), "r"(a0));
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3;
}
extern "C" __global__ void op_lop3(int* out, int n) {
  int a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b = blockIdx.x;
  for (int i = 0; i < n; ++i) {
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(a0) : "r"(b), "r"(a1));
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(a1) : "r"(b), "r"(a2));
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(a2) : "r"(b), "r"(a3));
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(a3) : "r"(b), "r"(a0));
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3;
}
extern "C" __global__ void op_ffma(int* out, int n) {
  float a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b = blockIdx.x * 1e-9f;
  for (int i = 0; i < n; ++i) {
    asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a0) : "f"(b), "f"(a1));
    asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a1) : "f"(b), "f"(a2));
    asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a2) : "f"(b), "f"(a3));
    asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a3) : "f"(b), "f"(a0));
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = (int)(a0 + a1 + a2 + a3);
}
"""


def gpu_state() -> tuple[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def cool(limit: int = 74) -> None:
    t, _ = gpu_state()
    while t > limit:
        time.sleep(3)
        t, _ = gpu_state()


def set_cap(mhz: int) -> None:
    subprocess.run(["nvidia-smi", "-lgc", f"300,{mhz}"], capture_output=True)
    time.sleep(0.3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    args = ap.parse_args()
    try:
        restore = open("/run/thermal-gov.ceil").read().strip()
    except OSError:
        restore = "1000"
    mod = cp.RawModule(code=MICRO)
    out = cp.zeros(80 * 256, dtype=cp.int32)
    try:
        for cap in (1000, 700):
            cool()
            set_cap(cap)
            for op in ("op_dp4a", "op_lop3", "op_ffma"):
                fn = mod.get_function(op)
                n = 20000
                fn((80,), (256,), (out, cp.int32(n)))
                cp.cuda.Device().synchronize()
                t0 = time.perf_counter()
                fn((80,), (256,), (out, cp.int32(n)))
                cp.cuda.Device().synchronize()
                dt = time.perf_counter() - t0
                ops = 80 * 256 * n * 4
                temp, clk = gpu_state()
                print(f"cap {cap}: {op}: {ops / dt / 1e9:7.1f} G lane-ops/s = {ops / dt / 1e6 / clk / 10:5.1f}/clk/SM"
                      f"  [{temp}C {clk}MHz]")
    finally:
        set_cap(int(restore))

    from deepinfer.moe.gguf_index import GGUFIndex

    with GGUFIndex(args.model) as index:
        mats = []
        for name in ("blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"):
            info = index.tensor(name)
            raw = torch.from_numpy(index.read_raw(info, copy=True)).cuda()
            mats.append(K.QTensor.from_raw(int(info.qtype), int(info.dims[1]), int(info.dims[0]), raw))
    try:
        for cap in (1000, 700):
            for T in (1, 2):
                for R in (2, 8):
                    cool()
                    set_cap(cap)
                    act = K.Q8Act(T, 4096, "cuda")
                    K.quant_q8(torch.randn(T, 4096, device="cuda"), act)
                    outs = [torch.zeros(T, m.rows, device="cuda") for m in mats]
                    plan = K.GemvPlan([(m, o, False) for m, o in zip(mats, outs)], act, T, rows_per_warp=R)
                    for _ in range(3):
                        plan()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(40):
                        plan()
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) / 40
                    nbytes = sum(m.nbytes for m in mats)
                    temp, clk = gpu_state()
                    print(f"cap {cap}: gate+up T={T} R={R}: {dt * 1e6:7.1f} us {nbytes / dt / 1e9:6.1f} GB/s"
                          f"  [{temp}C {clk}MHz]")
    finally:
        set_cap(int(restore))


if __name__ == "__main__":
    main()
