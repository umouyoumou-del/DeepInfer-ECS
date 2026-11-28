"""fp32 reference forward of an `hf_olmo` checkpoint, written from OLMo's own model code (not from the GGUF).

Used only to validate olmo_hf_to_gguf.py: greedy tokens and top-1 log-probs of this reference vs llama.cpp on the
converted F16 GGUF.  Full recompute per token (the sequences are short), no cache, no tricks.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/di_work/spec")
from olmo_hf_to_gguf import load_safetensors  # noqa: E402

ckpt_dir, prompts_json, n_new, out_json = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cfg = json.load(open(f"{ckpt_dir}/config.json"))
d, nh, nl, eps = cfg["d_model"], cfg["n_heads"], cfg["n_layers"], cfg["layer_norm_eps"]
hs = d // nh
W = {k: torch.from_numpy(np.array(v)).cuda() for k, v in load_safetensors(f"{ckpt_dir}/model.safetensors").items()}
p = "model.transformer."


def rms(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rotate_half(x):
    B, h, T, s = x.shape
    x1, x2 = x.view(B, h, T, 2, s // 2).unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


def forward(ids):
    T = len(ids)
    x = W[p + "wte.weight"][torch.tensor(ids, device="cuda")][None]
    inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, hs, 2, device="cuda", dtype=torch.float) / hs))
    freqs = torch.einsum("i,j->ij", torch.arange(T, device="cuda", dtype=torch.float), inv)
    pos = torch.cat((freqs, freqs), dim=-1)
    sin, cos = pos.sin()[None, None], pos.cos()[None, None]
    for i in range(nl):
        b = f"{p}blocks.{i}."
        h = rms(x, W[b + "attn_norm.weight"])
        q, k, v = (h @ W[b + "att_proj.weight"].T).split((d, d, d), dim=-1)
        q, k, v = (t.view(1, T, nh, hs).transpose(1, 2) for t in (q, k, v))
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a.transpose(1, 2).reshape(1, T, d) @ W[b + "attn_out.weight"].T
        h = rms(x, W[b + "ff_norm.weight"]) @ W[b + "ff_proj.weight"].T
        up, gate = h.chunk(2, dim=-1)
        x = x + (F.silu(gate) * up) @ W[b + "ff_out.weight"].T
    return rms(x, W[p + "ln_f.weight"]) @ W[p + "ff_out.weight"].T


torch.backends.cuda.matmul.allow_tf32 = False
out = []
with torch.no_grad():
    for ids in json.load(open(prompts_json)):
        ids = list(ids)
        toks, lps = [], []
        for _ in range(n_new):
            lp = forward(ids)[0, -1].double().log_softmax(-1)
            top = torch.topk(lp, 2)
            toks.append(int(top.indices[0]))
            lps.append([float(top.values[0]), float(top.values[0] - top.values[1])])
            ids.append(toks[-1])
        out.append({"tokens": toks, "top1_logprob_and_gap": lps})
json.dump(out, open(out_json, "w"))
print("reference done:", [o["tokens"][:8] for o in out])
