"""Logit margin at the first token where the fast path and llama.cpp disagree (4B, prompt 3 of ref_compare)."""
import json
import os
import sys

sys.path[:0] = ["/root/di_work/src", "/root/di_work"]
import torch
from tokenizers import Tokenizer

from deepinfer.qwen35.fast import FastQwen35, SamplingParams
import ref_compare

ref = json.load(open("/root/di_work/gate_runs/ref4b.json", encoding="utf-8"))
tok = Tokenizer.from_file("/opt/diq/meta/qwen35-4b/tokenizer.json")
rt = FastQwen35("/opt/diq/models/Qwen3.5-4B-Q4_K_M.gguf", max_ctx=4096, prefill_chunk=512, verbose=False)
rt.capture()
greedy = SamplingParams(temperature=0.0, top_k=1)
for i, prompt in enumerate(ref_compare.PROMPTS):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    lt = ref[i]["tokens"]
    plain, _ = rt.generate(ids, greedy, max_new_tokens=48, stop_ids=[248046, 248044], speculative=False)
    k = next((n for n, (a, b) in enumerate(zip(plain, lt)) if a != b), None)
    if k is None:
        print(f"prompt {i}: identical over {min(len(plain), len(lt))} tokens")
        continue
    out, _ = rt.generate(ids, greedy, max_new_tokens=k + 1, stop_ids=[248046, 248044], speculative=False)
    logits = rt.logits[0].float()
    top = torch.topk(logits, 5)
    ours, theirs = out[k], lt[k]
    print(f"prompt {i}: first difference at token {k}: ours {ours} {tok.decode([ours])!r} logit "
          f"{logits[ours].item():.4f}, llama.cpp {theirs} {tok.decode([theirs])!r} logit {logits[theirs].item():.4f}, "
          f"gap {logits[ours].item() - logits[theirs].item():.4f}")
    print("    top5:", [(int(t), tok.decode([int(t)]), round(float(v), 4)) for v, t in zip(top.values, top.indices)])
