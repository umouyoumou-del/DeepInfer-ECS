"""Batched decode throughput of Nyx-RP-9B on the A2 (``qwen35.batch.BatchDecoder``), and agreement with single-stream.

Loads the GGUF once (``FastQwen35``, no MTP block, fp16 KV, embedding in host memory to leave VRAM for
the batch state), then for each batch size B: B different chat prompts are prefilled, ``--steps``
greedy tokens decoded for all of them in batched steps, and the aggregate decode rate printed
(``B * steps / decode seconds``; prefill reported separately).  ``--check`` sequences are also decoded
alone with ``FastQwen35.generate`` (greedy, plain) and compared token by token; at the first
difference the single-stream top-2 margin is printed, to tell near-ties from errors.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import torch

from deepinfer.qwen35.batch import BatchDecoder
from deepinfer.qwen35.fast import FastQwen35, SamplingParams

TOPICS = [
    "the water cycle", "how vaccines work", "black holes", "photosynthesis", "the French revolution",
    "compound interest", "how a CPU executes code", "plate tectonics", "the immune system", "jazz history",
    "machine learning", "the Roman empire", "climate change", "how bridges carry load", "the internet",
    "quantum computing", "the human heart", "volcanoes", "the stock market", "renewable energy",
    "the printing press", "honeybees", "the moon landing", "DNA replication", "coral reefs", "the Silk Road",
    "electric cars", "sleep", "the periodic table", "earthquakes", "ancient Egypt", "music theory",
]
STYLES = ["Explain {} to a ten-year-old.", "Write a short story that involves {}.",
          "List five surprising facts about {}.", "Write a haiku and then a paragraph about {}."]


def prompts(tok, n: int) -> list[list[int]]:
    out = []
    for i in range(n):
        text = STYLES[(i // len(TOPICS)) % len(STYLES)].format(TOPICS[i % len(TOPICS)])
        chat = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        out.append(tok.encode(chat, add_special_tokens=False).ids)
    return out


class GpuSampler:
    """nvidia-smi every 0.5 s in a thread: SM clock, temperature, power, GPU utilisation (all processes)."""

    def __init__(self) -> None:
        self.rows: list[list[float]] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        q = "clocks.sm,temperature.gpu,power.draw,utilization.gpu"
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip()
            try:
                self.rows.append([time.perf_counter()] + [float(v) for v in out.split(",")])
            except ValueError:
                pass
            self._stop.wait(0.5)

    def __enter__(self) -> "GpuSampler":
        self._th.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._th.join()

    def summary(self, t0: float = float("-inf"), t1: float = float("inf")) -> dict:
        rows = [r[1:] for r in self.rows if t0 <= r[0] <= t1]
        if not rows:
            return {}
        cols = list(zip(*rows))
        return {"samples": len(rows), "sm_mhz_min": min(cols[0]), "sm_mhz_mean": round(sum(cols[0]) / len(cols[0])),
                "temp_c_max": max(cols[1]), "power_w_mean": round(sum(cols[2]) / len(cols[2]), 1),
                "util_pct_mean": round(sum(cols[3]) / len(cols[3]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf", default="/opt/diq/models/Nyx-RP-9B-Instruct-2608-v1.Q4_K_M.gguf")
    parser.add_argument("--meta", default="/opt/diq/meta/nyx-rp-9b")
    parser.add_argument("--batches", default="16,32,48,64")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--check", type=int, default=4, help="sequences also decoded alone and compared")
    parser.add_argument("--prefill", choices=("single", "batched"), default="single",
                        help="single: prompts prefilled one by one by FastQwen35; batched: through the batched step")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    fast = FastQwen35(args.gguf, max_ctx=1024, enable_draft=False, kv_cache="f16", embed_on_host=True)
    fast.capture()
    free0 = torch.cuda.mem_get_info()[0]
    print(f"loaded: {fast.weight_bytes() / 2**30:.2f} GiB weights on the GPU, {free0 / 2**30:.2f} GiB free", flush=True)
    report = {"gguf": os.path.basename(args.gguf), "steps": args.steps, "runs": []}
    for B in (int(b) for b in args.batches.split(",")):
        ps = prompts(tok, B)
        ctx = max(len(p) for p in ps) + args.steps + 8
        dec = BatchDecoder(fast, B, ctx)
        gpu_c0 = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True).stdout.strip()
        torch.cuda.synchronize()
        free1 = torch.cuda.mem_get_info()[0]
        with GpuSampler() as gpu:
            if args.prefill == "batched":
                outs, stats = dec.generate_batched(ps, args.steps)
            else:
                outs, stats = dec.generate(ps, args.steps)
        stats["gpu_decode"] = gpu.summary(*stats.pop("t_decode"))
        stats["gpu_all"] = gpu.summary()
        stats["vram_state_gib"] = round((free0 - free1) / 2**30, 2)
        stats["vram_free_gib"] = round(torch.cuda.mem_get_info()[0] / 2**30, 2)
        stats["prompt_tokens"] = [len(p) for p in ps]
        stats["gpu_before_c"] = gpu_c0
        # agreement with single-stream greedy decoding
        checks = []
        for i in range(min(args.check, B)):
            ref, _ = fast.generate(ps[i], SamplingParams(temperature=0.0, top_k=1), max_new_tokens=args.steps + 1,
                                   speculative=False)
            got = outs[i][: len(ref)]
            same = next((k for k, (a, b) in enumerate(zip(ref, got)) if a != b), None)
            row = {"seq": i, "compared": min(len(ref), len(got)), "first_diff": same}
            if same is not None:
                # margin of the single-stream run at the divergence: re-prefill prompt + common prefix
                fast.prefill(ps[i] + ref[:same], mtp=False)
                top = torch.topk(fast.logits[0], 2)
                row["margin"] = round(float(top.values[0] - top.values[1]), 4)
                row["tokens"] = [ref[same], got[same]]
            checks.append(row)
        stats["checks"] = checks
        report["runs"].append(stats)
        print(json.dumps(stats), flush=True)
        del dec
        torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
