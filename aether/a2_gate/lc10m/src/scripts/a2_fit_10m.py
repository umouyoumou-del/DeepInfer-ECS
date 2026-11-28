"""Does one layer of a 10M-token locate fit on the A2, and how long does it take?  (~5 min)

Sizes the stage the way ``DiskStager.begin`` does for the run's largest query (question +
256 answer tokens, ~298 tokens), fills one 10,002,048-slot layer with random fp8 latents
(VRAM part on the GPU, the rest in pinned RAM - nothing is read from disk), and runs
``locate_attention`` for that query and for a bare 17-token question with the run's launch
settings.  Reports peak VRAM, the process's RSS, and seconds per layer: the numbers the 10M
answer phase is planned with.
"""

from __future__ import annotations

import argparse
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
from deepinfer.moe.latent_mla import (  # noqa: E402
    DualChunkPositions, LatentKVCache, LatentRope, MLAWeights, extent_regions, quantize_fp8_groups,
)
from deepinfer.moe.latent_stream import LayerStage  # noqa: E402

_GIB = 2**30


def rss_gib() -> float:
    with open("/proc/self/status", encoding="ascii") as handle:
        return next(int(line.split()[1]) for line in handle if line.startswith("VmRSS")) / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default="/opt/diq/models/coder-v2-lite")
    parser.add_argument("--meta-root", default="/opt/diq/meta")
    parser.add_argument("--slots", type=int, default=10_002_048)
    parser.add_argument("--big", type=int, default=298)
    parser.add_argument("--vram-reserve-gib", type=float, default=0.6)
    parser.add_argument("--temps-gib", type=float, default=2.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    gguf, meta, trained = MODELS["coder"]
    rt = DeepSeekV2LiteGGUFRuntime(
        os.path.join(args.models_dir, gguf), meta_dir=os.path.join(args.meta_root, meta), device="cuda:0", verbose=False,
    )
    rt.expert_store.clear_gpu_cache()
    rt.expert_store.set_gpu_cache_active(False)
    torch.cuda.empty_cache()
    device = rt.device
    free = torch.cuda.mem_get_info()[0]
    n = args.slots
    blocks = -(-n // 64)
    lbm = blocks * args.big * 16 * 4
    per_slot = LatentKVCache.bytes_per_token(1, "fp8")
    vram = free - int(args.vram_reserve_gib * _GIB)
    gpu_slots = max(0, min(n, (vram - lbm - int(args.temps_gib * _GIB)) // per_slot))
    report = {"slots": n, "free_vram_gib": round(free / _GIB, 2), "gpu_slots": gpu_slots, "host_slots": n - gpu_slots,
              "lbm_gib": round(lbm / _GIB, 2), "rss_before_gib": round(rss_gib(), 2)}
    print(json.dumps(report), flush=True)
    t = time.perf_counter()
    stage = LayerStage(length=n, gpu_tokens=gpu_slots, kv_dtype="fp8", device=device)
    generator = torch.Generator(device=device).manual_seed(0)
    step = 1 << 17
    for start in range(0, n, step):
        count = min(step, n - start)
        latent = torch.randn(count, 512, device=device, dtype=torch.float16, generator=generator)
        pe = torch.randn(count, 64, device=device, dtype=torch.float16, generator=generator)
        values, scale = quantize_fp8_groups(latent)
        for where, lo, hi, offset in stage._segments(start, start + count):
            a, b = lo - start, hi - start
            target_latent, target_scale, target_pe = stage.tier_arrays(where)
            target_latent[0, offset : offset + b - a].copy_(values[a:b])
            target_scale[0, offset : offset + b - a].copy_(scale[a:b])
            target_pe[0, offset : offset + b - a].copy_(pe[a:b])
    torch.cuda.synchronize()
    stage.length = n
    report["fill_seconds"] = round(time.perf_counter() - t, 1)
    report["rss_staged_gib"] = round(rss_gib(), 2)
    attention = rt.model.model.layers[5].self_attn
    weights = MLAWeights.from_attention(attention)
    rope = LatentRope.from_attention(attention, rt.config)
    positions = DualChunkPositions(trained, trained * 3 // 4, -1)
    regions = extent_regions([[0, n, 0]], n, positions)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for tokens in (17, args.big):
        q_nope = torch.randn(tokens, 16, 128, device=device, dtype=torch.float16, generator=generator)
        q_pe = torch.randn(tokens, 16, 64, device=device, dtype=torch.float16, generator=generator)
        latent = torch.randn(tokens, 512, device=device, dtype=torch.float16, generator=generator)
        pe = torch.randn(tokens, 64, device=device, dtype=torch.float16, generator=generator)
        torch.cuda.synchronize()
        t = time.perf_counter()
        attended, mass = latent_locate.locate_attention(
            weights, stage, 0, q_nope, q_pe, latent, pe, n, regions, positions=positions, rope=rope,
            length=n, blocks=blocks, reduce="max", num_warps=4,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t
        report[f"locate_{tokens}_seconds_per_layer"] = round(seconds, 2)
        report[f"locate_{tokens}_tflops"] = round(tokens * 16 * n * 2176 / seconds / 1e12, 2)
        report[f"mass_finite_{tokens}"] = bool(torch.isfinite(mass).all())
        del attended, mass
    report["peak_extra_vram_gib"] = round((torch.cuda.max_memory_allocated() - base) / _GIB, 2)
    report["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / _GIB, 2)
    free_after, total = torch.cuda.mem_get_info()
    report["vram_free_at_end_gib"] = round(free_after / _GIB, 2)
    report["rss_end_gib"] = round(rss_gib(), 2)
    with open("/proc/meminfo", encoding="ascii") as handle:
        report["mem_available_gib"] = round(
            next(int(line.split()[1]) for line in handle if line.startswith("MemAvailable")) / 2**20, 2)
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    stage.free()


if __name__ == "__main__":
    main()
