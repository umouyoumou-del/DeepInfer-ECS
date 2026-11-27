"""Run one fast-path GEMV a few times eagerly (for ncu).

    ncu --kernel-name regex:gemv --launch-skip 2 --launch-count 1 \
        python scripts/prof_qwen35_gemv.py MODEL.gguf --tokens 2 --rows-per-warp 8
"""

from __future__ import annotations

import argparse

import torch

from deepinfer.moe.gguf_index import GGUFIndex
from deepinfer.qwen35 import kernels as K


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--rows-per-warp", type=int, default=8)
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--names", nargs="+", default=["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"])
    args = ap.parse_args()
    mats = []
    with GGUFIndex(args.model) as index:
        for name in args.names:
            info = index.tensor(name)
            raw = torch.from_numpy(index.read_raw(info, copy=True)).cuda()
            mats.append(K.QTensor.from_raw(int(info.qtype), int(info.dims[1]), int(info.dims[0]), raw))
    T = args.tokens
    act = K.Q8Act(T, mats[0].cols, "cuda")
    K.quant_q8(torch.randn(T, mats[0].cols, device="cuda"), act)
    outs = [torch.zeros(T, m.rows, device="cuda") for m in mats]
    plan = K.GemvPlan([(m, o, False) for m, o in zip(mats, outs)], act, T,
                      rows_per_warp=args.rows_per_warp, grid=args.grid)
    for _ in range(5):
        plan()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
