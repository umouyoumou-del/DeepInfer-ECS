"""Greedy parity vs. a running llama-server + decode speed of the fast Qwen3.5 path.

    python scripts/qwen35_fast_check.py MODEL.gguf --meta META_DIR [--llama http://127.0.0.1:8448]

Checks, per prompt: plain greedy decode, MTP-speculative greedy decode (must give
the same tokens) and llama.cpp's greedy output; then a sampled run with
MaiBot's settings.  The llama-server API key is read from LLAMA_API_KEY or the
llamacpp-nyx systemd unit and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

import torch

from deepinfer.qwen35.fast import FastQwen35, SamplingParams

PROMPTS = [
    "<|im_start|>user\n用三句话介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a haiku about autumn rain."
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>system\n你是群聊里的猫娘角色，说话可爱，喜欢在句尾加“喵”。<|im_end|>\n<|im_start|>user\n"
    "今天下雨了，我不想去上课，你怎么看？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
]


def cool(limit: int = 76) -> None:
    """Wait until the passively cooled GPU is back under ``limit`` C (keeps runs comparable)."""
    while True:
        try:
            t = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.split()[0])
        except Exception:
            return
        if t <= limit:
            return
        time.sleep(3)


def llama_key() -> str:
    key = os.environ.get("LLAMA_API_KEY")
    if key:
        return key
    try:
        unit = subprocess.run(["systemctl", "cat", "llamacpp-nyx"], capture_output=True, text=True).stdout
        m = re.search(r"--api-key\s+(\S+)", unit)
        return m.group(1) if m else ""
    except Exception:
        return ""


def llama_greedy(url: str, prompt: str, n: int) -> tuple[list[int], str, dict]:
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0.0, "top_k": 1, "cache_prompt": False,
                       "return_tokens": True, "samplers": ["top_k"]}).encode()
    req = urllib.request.Request(url + "/completion", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + llama_key()})
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.loads(r.read().decode())
    return res.get("tokens", []), res.get("content", ""), res.get("timings", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--llama", default="http://127.0.0.1:8448")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--no-llama", action="store_true")
    ap.add_argument("--bench-pos", type=int, nargs="*", default=[16, 2048, 6000])
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.meta, "tokenizer.json"))
    t0 = time.time()
    rt = FastQwen35(args.model, max_ctx=args.ctx)
    print(f"load {time.time() - t0:.1f}s, weights {rt.weight_bytes() / 2**30:.2f} GiB, "
          f"vram {torch.cuda.memory_allocated() / 2**30:.2f} GiB, mtp={rt.has_mtp}", flush=True)
    t0 = time.time()
    rt.capture()
    print(f"capture {time.time() - t0:.1f}s", flush=True)
    greedy = SamplingParams(temperature=0.0, top_k=1)
    maibot = SamplingParams(temperature=0.4, top_k=40, top_p=0.95, min_p=0.05, seed=7)
    stop = [248046, 248044]
    for prompt in PROMPTS:
        ids = tok.encode(prompt, add_special_tokens=False).ids
        cool()
        plain, st0 = rt.generate(ids, greedy, max_new_tokens=args.n, stop_ids=stop, speculative=False)
        cool()
        out, st = rt.generate(ids, greedy, max_new_tokens=args.n, stop_ids=stop, speculative=True)
        text = tok.decode(out, skip_special_tokens=False)
        print(f"\n[deepinfer] prompt {len(ids)} tok, prefill {st.prefill_s * 1000:.0f} ms; plain "
              f"{st0.decode_tps:.2f} tok/s; MTP {st.completion_tokens} tok at {st.decode_tps:.2f} tok/s "
              f"(accept {getattr(rt, 'last_accept_rate', 0):.2f}); MTP tokens == plain tokens: {out == plain}")
        print("   ", repr(text[:240]))
        if not args.no_llama:
            cool()
            ltoks, ltext, timings = llama_greedy(args.llama, prompt, len(plain) or args.n)
            first_diff = next((i for i, (a, b) in enumerate(zip(plain, ltoks)) if a != b), None)
            match = first_diff if first_diff is not None else min(len(plain), len(ltoks))
            print(f"[llama.cpp] {len(ltoks)} tok at {timings.get('predicted_per_second', 0):.2f} tok/s, prompt "
                  f"{timings.get('prompt_per_second', 0):.1f} tok/s; identical prefix {match}/{len(plain)}")
        cool()
        samp, st2 = rt.generate(ids, maibot, max_new_tokens=args.n, stop_ids=stop, speculative=True)
        print(f"[deepinfer] MaiBot sampling + MTP: {st2.completion_tokens} tok at {st2.decode_tps:.2f} tok/s "
              f"(accept {rt.last_accept_rate:.2f}): {tok.decode(samp, skip_special_tokens=False)[:100]!r}",
              flush=True)
    for pos in args.bench_pos:
        cool()
        dt = rt.bench_decode(24, pos=pos)
        cool()
        dm = rt.bench_decode(24, pos=pos, speculative=True) if rt.has_mtp else float("nan")
        print(f"pos {pos}: plain step {dt * 1000:.2f} ms ({1 / dt:.2f} tok/s); MTP step {dm * 1000:.2f} ms "
              f"-> {1.67 / dm:.1f} tok/s at 0.67 acceptance", flush=True)


if __name__ == "__main__":
    main()
