"""Where the expert transfers go on the A2: store paths vs a raw read + H2D of one layer.

Times, with the GGUF warm in the page cache:

* ``store.load_experts(layer, 16 experts)`` - what ``moe_prefill`` does per group;
* one MoE layer of ``layer.mlp`` for 1 and 17 tokens - the small-batch (decode) path;
* the raw floor: read the layer's three expert tensors (64 experts) from the file into
  pinned memory, copy them to the GPU, and dequantize them in groups of 16 - and checks that
  the dequantized weights equal ``load_experts``'s bit for bit.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from needle_longctx import MODELS  # noqa: E402

from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime  # noqa: E402
from deepinfer.moe.gpu_quant import dequantize_matrix  # noqa: E402
from deepinfer.moe.latent_stream import HostBuffer  # noqa: E402


def timed(fn, repeats=3):
    best = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return out, best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--layers", default="1,13,26")
    parser.add_argument("--stress", type=int, default=0,
                        help="also run moe_prefill N times per layer on one 16K-token input and compare outputs bitwise")
    args = parser.parse_args()
    gguf, meta, _ = MODELS["coder"]
    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta), device="cuda:0", verbose=False,
    )
    store = rt.expert_store
    store.clear_gpu_cache()
    store.set_gpu_cache_active(False)
    print("gpu cache enabled:", store.gpu_cache_enabled(), "fused:", getattr(rt, "requested_fused_moe", None), flush=True)
    layers = [int(x) for x in args.layers.split(",")]
    index = store.index
    for layer in layers:
        specs = [store._specs[(layer, p)] for p in ("gate", "up", "down")]
        nbytes = [s.bytes_per_expert * 64 for s in specs]
        _, t16 = timed(lambda: store.load_experts(layer, list(range(16))))
        print(f"layer {layer}: load_experts 16: {t16 * 1e3:.0f} ms "
              f"({sum(s.bytes_per_expert for s in specs) * 16 / t16 / 1e9:.2f} GB/s); quant {[s.quant_type for s in specs]}",
              flush=True)
        buffer = HostBuffer(sum(nbytes))

        def raw():
            offset = 0
            with open(index.path, "rb", buffering=0) as handle:
                for spec, size in zip(specs, nbytes):
                    base = index.data_start + index.tensor(spec.name).offset
                    view = memoryview(buffer.array)[offset : offset + size]
                    got = 0
                    while got < size:
                        got += os.preadv(handle.fileno(), [view[got:]], base + got)
                    offset += size
            return buffer.tensor.to(rt.device, non_blocking=True)

        gpu, t_raw = timed(raw)
        print(f"  raw read+H2D of 64 experts ({sum(nbytes) / 2**20:.0f} MiB): {t_raw * 1e3:.0f} ms "
              f"({sum(nbytes) / t_raw / 1e9:.2f} GB/s)", flush=True)
        reference = store.load_experts(layer, list(range(16, 32)))
        offsets = [0, nbytes[0], nbytes[0] + nbytes[1]]
        same = True
        for p, (spec, base) in enumerate(zip(specs, offsets)):
            packed = gpu[base + 16 * spec.bytes_per_expert : base + 32 * spec.bytes_per_expert]
            matrix = dequantize_matrix(packed, spec.quant_type, out_features=16 * spec.out_features, in_features=spec.in_features)
            same &= bool(torch.equal(matrix.view(16, spec.out_features, spec.in_features), reference[p]))
        print(f"  dequantized group 16..31 identical to load_experts: {same}", flush=True)
        del gpu, reference
        buffer.close()
        mlp = rt.model.model.layers[layer].mlp
        for tokens in (1, 17):
            x = torch.randn(1, tokens, 2048, dtype=torch.float16, device=rt.device) * 0.1
            _, t = timed(lambda: mlp(x))
            print(f"  layer.mlp, {tokens} token(s): {t * 1e3:.0f} ms", flush=True)
    if args.stress:
        from deepinfer.moe.deepseek_longctx import moe_prefill

        generator = torch.Generator(device=rt.device).manual_seed(0)
        for layer in layers:
            mlp = rt.model.model.layers[layer].mlp
            x = torch.randn(16384, 2048, dtype=torch.float16, device=rt.device, generator=generator) * 0.1
            outputs = []
            began = time.perf_counter()
            for _ in range(args.stress):
                outputs.append(moe_prefill(store, mlp, x, layer).view(torch.uint8).sum(dtype=torch.int64).item())
            torch.cuda.synchronize()
            distinct = sorted(set(outputs))
            print(f"layer {layer}: moe_prefill x{args.stress} on 16K tokens, {len(distinct)} distinct output "
                  f"checksum(s) {'(deterministic)' if len(distinct) == 1 else distinct[:4]} "
                  f"in {time.perf_counter() - began:.0f} s", flush=True)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
