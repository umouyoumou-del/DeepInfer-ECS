"""Teacher-forced check: llama.cpp's greedy sequence fed through our eager OLMoE decoder, position by position."""
import json
import sys

sys.path[:0] = ["/root/di_work/src", "/root/di_work/src/scripts"]
import torch

import bench_olmoe_decode as B
from deepinfer.moe.gguf_index import GGUFIndex
from deepinfer.moe.olmoe_layer import OLMoEKVKache
from deepinfer.moe.olmoe_model import forward
from deepinfer.moe.olmoe_spec import spec_from_gguf

GGUF = "/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
saved = json.load(open("/root/di_work/gate_runs/olmoe_llama_ref.json"))
index = GGUFIndex(GGUF)
spec = spec_from_gguf(index)
weights, stack = B.load_model(index, spec, spec.block_count, torch.device("cuda"), dense_fp16=True)
for i, (prompt, ref) in enumerate(zip(saved["prompts"], saved["refs"])):
    toks = ref[0]
    seq = list(prompt) + toks
    cache = OLMoEKVKache()
    disagree, gaps = [], []
    with torch.no_grad():
        for pos, t in enumerate(seq[:-1]):
            logits = forward(torch.tensor([[t]], device="cuda"), weights, stack, num_heads=spec.head_count,
                             eps=spec.rms_eps, rope_base=spec.rope_base, top_k=spec.expert_used_count,
                             cache=cache)[0, -1].float()
            if pos < len(prompt) - 1:
                continue
            want = seq[pos + 1]
            ours = int(logits.argmax())
            gap = float(logits[ours] - logits[want])
            gaps.append(gap)
            if ours != want:
                disagree.append((pos + 1 - len(prompt), ours, want, round(gap, 4)))
    print(f"prompt {i}: {len(toks)} teacher-forced positions, our argmax differs at {len(disagree)}: {disagree[:8]}")
    print(f"    max gap where we disagree {max([d[3] for d in disagree], default=0):.4f}; "
          f"llama text: {B.detokenize(index, toks)[:120]!r}")
