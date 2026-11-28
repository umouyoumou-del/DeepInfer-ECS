"""DeepInfer's own OLMoE path on the A2: what a T-token verification would cost, and why MoE makes it grow.

1. fused decoder step (one CUDA-graph replay, T = 1), device time per token over 64 self-fed steps;
2. OLMoEFusedPrefill.run(ids[:T]), T = 1..12, the graph of one batched pass (tensor-core GEMMs, device-side expert
   dispatch).  It starts a new sequence, i.e. the cost of verifying T tokens at short context minus the LM head on
   the T-1 extra positions (prefill only takes the last position's argmax);
3. routing: llama.cpp's greedy sequences teacher-forced through the eager path with route_topk recorded, then the
   mean number of distinct experts per layer touched by T consecutive tokens -- the expert weights a T-token
   verification has to read -- against independent uniform routing 64 * (1 - (56/64)^T).
"""
import json
import statistics
import sys
import time

sys.path[:0] = ["/root/di_work/src", "/root/di_work/src/scripts"]
import torch  # noqa: E402

import bench_olmoe_decode as B  # noqa: E402
from deepinfer.moe import olmoe_mlp, olmoe_packed  # noqa: E402
from deepinfer.moe.gguf_index import GGUFIndex  # noqa: E402
from deepinfer.moe.olmoe_layer import OLMoEKVKache  # noqa: E402
from deepinfer.moe.olmoe_model import forward  # noqa: E402
from deepinfer.moe.olmoe_prefill import OLMoEFusedPrefill  # noqa: E402
from deepinfer.moe.olmoe_spec import spec_from_gguf  # noqa: E402

GGUF = "/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
tgt = json.load(open("/root/di_work/spec/runs/target.json"))
index = GGUFIndex(GGUF)
spec = spec_from_gguf(index)
weights, stack = B.load_model(index, spec, spec.block_count, torch.device("cuda"), dense_fp16=True)
fused = B.fused_model(index, spec, weights, stack)
dec = B.FusedStep(fused, spec, layers=spec.block_count, top_k=spec.expert_used_count, max_len=512).decoder
out = {}

# 1. decode step
dec.reset()
for t in tgt["prompts"][0]:
    dec.step(int(t))
torch.cuda.synchronize()
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record()
for _ in range(64):
    dec.step()
e.record()
e.synchronize()
out["decode_ms"] = s.elapsed_time(e) / 64
print(f"fused decode step: {out['decode_ms']:.2f} ms/token (device, 64 self-fed steps)", flush=True)

# 2. batched pass of T tokens
pf = OLMoEFusedPrefill(dec, max_tokens=16)
seq = tgt["prompts"][0] + tgt["seqs"][0]
curve = {}
for T in range(1, 13):
    ids = seq[:T]
    pf.run(ids)
    torch.cuda.synchronize()
    walls, gpus = [], []
    for _ in range(15):
        s.record()
        t0 = time.perf_counter()
        pf.run(ids)
        t1 = time.perf_counter()
        e.record()
        e.synchronize()
        walls.append((t1 - t0) * 1e3)
        gpus.append(s.elapsed_time(e))
    curve[T] = {"wall_ms": statistics.median(walls), "gpu_ms": statistics.median(gpus)}
    print(f"prefill pass T={T:2d}: {curve[T]['gpu_ms']:6.2f} ms device, {curve[T]['wall_ms']:6.2f} ms wall", flush=True)
out["prefill_curve"] = curve
del pf
torch.cuda.empty_cache()

# 3. routing
routes = []
orig_packed, orig_mlp = olmoe_packed.route_topk, olmoe_mlp.route_topk


def recorder(orig):
    def hook(*args, **kwargs):
        ids, w = orig(*args, **kwargs)
        routes.append(ids.detach().reshape(-1).tolist())
        return ids, w
    return hook


olmoe_packed.route_topk, olmoe_mlp.route_topk = recorder(orig_packed), recorder(orig_mlp)
L, E, K = spec.block_count, spec.expert_count, spec.expert_used_count
per_prompt = []
with torch.no_grad():
    for prompt, gen in zip(tgt["prompts"], tgt["seqs"]):
        routes.clear()
        cache = OLMoEKVKache()
        full = prompt + gen
        for t in full[:-1]:
            forward(torch.tensor([[t]], device="cuda"), weights, stack, num_heads=spec.head_count, eps=spec.rms_eps,
                    rope_base=spec.rope_base, top_k=K, cache=cache)
        assert len(routes) == L * (len(full) - 1), (len(routes), L, len(full))
        per_pos = [routes[i * L:(i + 1) * L] for i in range(len(full) - 1)]
        per_prompt.append(per_pos[len(prompt) - 1:])   # positions whose output is a generated token
olmoe_packed.route_topk, olmoe_mlp.route_topk = orig_packed, orig_mlp
union = {}
for T in range(1, 10):
    sizes = []
    for pos in per_prompt:
        for p in range(len(pos) - T + 1):
            for layer in range(L):
                sizes.append(len(set().union(*(pos[p + j][layer] for j in range(T)))))
    union[T] = {"mean": statistics.mean(sizes), "uniform": E * (1 - (1 - K / E) ** T)}
    print(f"T={T}: distinct experts per layer {union[T]['mean']:5.2f}  (uniform routing {union[T]['uniform']:5.2f}, "
          f"x{union[T]['mean'] / K:.2f} the experts of one token)", flush=True)
out["union"] = union
json.dump(out, open("/root/di_work/spec/runs/deepinfer_verify.json", "w"))
print("DI-DONE")
