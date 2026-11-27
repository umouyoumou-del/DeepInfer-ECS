"""Bandwidth of the fast Qwen3.5 GEMV kernels on real GGUF tensors.

    python scripts/bench_qwen35_gemv.py MODEL.gguf [--tokens 1 2] [--rpl 1 2 4]

Each case is replayed from a CUDA graph (no launch overhead); the number
printed is weight bytes read per second.  The passively cooled A2 throttles
after a few minutes of load, so every case first waits for <= --cool C.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import torch

from deepinfer.moe.gguf_index import GGUFIndex
from deepinfer.qwen35 import kernels as K


def gpu_state() -> tuple[int, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        t, c = out.strip().split(",")
        return int(t), int(c)
    except Exception:
        return 0, 0


def cool(limit: int) -> None:
    t, _ = gpu_state()
    while t > limit:
        time.sleep(3)
        t, _ = gpu_state()


def load(index: GGUFIndex, name: str) -> K.QTensor:
    info = index.tensor(name)
    raw = torch.from_numpy(index.read_raw(info, copy=True)).cuda()
    cols, rows = int(info.dims[0]), int(info.dims[1])
    qt = K.QTensor.from_raw(int(info.qtype), rows, cols, raw)
    del raw
    return qt


def bench_case(mats: list[K.QTensor], T: int, rpl: int, reps: int = 20, grid: int | None = None
               ) -> tuple[float, float, int]:
    k = mats[0].cols
    act = K.Act8(T, k, "cuda")
    K.quant_a8(torch.randn(T, k, device="cuda"), act)
    outs = [torch.zeros(T, m.rows, device="cuda") for m in mats]
    plan = K.GemvPlan([(m, o, False) for m, o in zip(mats, outs)], act, T, rows_per_lane=rpl, grid=grid)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            plan()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            plan()
    g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / (reps * 10)
    nbytes = sum(m.nbytes for m in mats)
    return dt, nbytes / dt / 1e9, plan.grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--full-layer", type=int, default=3)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--rpl", type=int, nargs="+", default=[2])
    ap.add_argument("--cool", type=int, default=74)
    ap.add_argument("--cases", nargs="+", default=None)
    ap.add_argument("--grids", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    p, f = f"blk.{args.layer}.", f"blk.{args.full_layer}."
    spec = {
        "gate_up": [p + "ffn_gate.weight", p + "ffn_up.weight"],
        "down": [p + "ffn_down.weight"],
        "qkv_z_ba": [p + n for n in ("attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight")],
        "ssm_out": [p + "ssm_out.weight"],
        "attn_qkv": [f + n for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight")],
        "attn_out": [f + "attn_output.weight"],
        "lm_head": ["output.weight"],
    }
    with GGUFIndex(args.model) as index:
        for label in args.cases or list(spec):
            mats = [load(index, n) for n in spec[label]]
            types = "/".join(K.QTYPES.get(m.qtype, str(m.qtype)) for m in mats)
            for T in args.tokens:
                for rpl, gsel in [(r, gg) for r in args.rpl for gg in args.grids]:
                    cool(args.cool)
                    dt, gbs, grid = bench_case(mats, T, rpl, grid=gsel or None)
                    temp, clk = gpu_state()
                    print(f"{label:<9} [{types:<27}] T={T} rpl={rpl} {sum(m.nbytes for m in mats) / 2**20:7.1f} MiB "
                          f"{dt * 1e6:8.1f} us {gbs:6.1f} GB/s grid={grid} [{temp}C {clk}MHz]", flush=True)
            del mats
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
