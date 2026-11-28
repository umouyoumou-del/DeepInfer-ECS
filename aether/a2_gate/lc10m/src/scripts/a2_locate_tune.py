"""Locate kernel launch settings on the A2: time and bitwise agreement with the default.

``locate_attention`` was tuned on a 4080 SUPER (block_m 32, block_n 32, 8 warps, 1 stage,
640 target programs).  The A2 has 10 SMs at <= 1 GHz, and at 10M slots a 274-token locate is
~2.6 PFLOP per pass, so the kernel's rate decides how long a question round takes.  This
sweeps the launch settings over one synthetic layer of fp8 latents (random, like
``bench_locate.py`` - the timing does not depend on the values) with real layer-0 weights,
and reports for each setting the time and whether mass and attention equal the default's
bit for bit.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from needle_longctx import MODELS  # noqa: E402

from deepinfer.moe import latent_locate  # noqa: E402
from deepinfer.moe.deepseek_v2_runtime import DeepSeekV2LiteGGUFRuntime  # noqa: E402
from deepinfer.moe.latent_mla import DualChunkPositions, LatentKVCache, LatentRope, MLAWeights, extent_regions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--slots", type=int, default=524288)
    parser.add_argument("--tokens", default="17,274")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    gguf, meta, trained = MODELS["coder"]
    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta), device="cuda:0", verbose=False,
    )
    device = rt.device
    attention = rt.model.model.layers[0].self_attn
    weights = MLAWeights.from_attention(attention)
    rope = LatentRope.from_attention(attention, rt.config)
    positions = DualChunkPositions(trained, trained * 3 // 4, -1)
    n_slots = args.slots
    cache = LatentKVCache(num_layers=1, capacity=n_slots, gpu_tokens=n_slots, kv_dtype="fp8", device=device)
    generator = torch.Generator(device=device).manual_seed(0)
    for start in range(0, n_slots, 1 << 17):
        count = min(1 << 17, n_slots - start)
        cache.write(0, start, torch.randn(count, 512, device=device, dtype=torch.float16, generator=generator),
                    torch.randn(count, 64, device=device, dtype=torch.float16, generator=generator))
    torch.cuda.synchronize()
    regions = extent_regions([[0, n_slots, 0]], n_slots, positions)
    blocks = -(-n_slots // 64)
    report = {"slots": n_slots, "gpu": torch.cuda.get_device_name(0), "runs": []}
    configs = [dict(block_m=32, block_n=32, num_warps=8, num_stages=1, target_programs=640)]
    for block_m, block_n, warps, stages in itertools.product((32, 64), (32, 64), (4, 8), (1, 2)):
        config = dict(block_m=block_m, block_n=block_n, num_warps=warps, num_stages=stages, target_programs=640)
        if config not in configs:
            configs.append(config)
    for tokens in (int(t) for t in args.tokens.split(",")):
        q_nope = torch.randn(tokens, 16, 128, device=device, dtype=torch.float16, generator=generator)
        q_pe = torch.randn(tokens, 16, 64, device=device, dtype=torch.float16, generator=generator)
        latent = torch.randn(tokens, 512, device=device, dtype=torch.float16, generator=generator)
        pe = torch.randn(tokens, 64, device=device, dtype=torch.float16, generator=generator)
        flops = tokens * 16 * n_slots * 2176
        default = None
        for config in configs:
            try:
                call = lambda: latent_locate.locate_attention(  # noqa: E731
                    weights, cache, 0, q_nope, q_pe, latent, pe, n_slots, regions, positions=positions, rope=rope,
                    length=n_slots, blocks=blocks, reduce="max", **config,
                )
                call()
                torch.cuda.synchronize()
                t = time.perf_counter()
                attended, mass = call()
                torch.cuda.synchronize()
                seconds = time.perf_counter() - t
            except Exception as error:  # noqa: BLE001 - an unsupported launch shape
                report["runs"].append({"tokens": tokens, **config, "error": str(error)[:200]})
                print(f"{tokens} tokens {config}: {error!s:.120}", flush=True)
                continue
            if default is None:
                default = (attended.clone(), mass.clone())
            same_mass = bool(torch.equal(mass, default[1]))
            same_attended = bool(torch.equal(attended, default[0]))
            rank_same = bool(torch.equal(torch.topk(mass, 64).indices, torch.topk(default[1], 64).indices))
            row = {"tokens": tokens, **config, "seconds": round(seconds, 3), "tflops": round(flops / seconds / 1e12, 2),
                   "mass_identical": same_mass, "attended_identical": same_attended, "top64_identical": rank_same,
                   "mass_max_rel": float(((mass - default[1]).abs() / default[1].abs().clamp_min(1e-30)).max())}
            report["runs"].append(row)
            print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
