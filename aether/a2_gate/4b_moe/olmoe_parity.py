"""OLMoE-1B-7B on the A2: greedy tokens of the eager / graph / fused decoders vs each other and vs llama.cpp."""
import json
import sys
import time
import urllib.request

sys.path[:0] = ["/root/di_work/src", "/root/di_work/src/scripts"]
import torch

import bench_olmoe_decode as B
from deepinfer.moe import olmoe_packed
from deepinfer.moe.gguf_index import GGUFIndex
from deepinfer.moe.olmoe_spec import spec_from_gguf

GGUF = "/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
N = 32


def llama_tokens(url: str, prompt_ids: list[int]) -> list[int]:
    body = json.dumps({"prompt": prompt_ids, "n_predict": N + 1, "temperature": 0.0, "top_k": 1, "cache_prompt": False,
                       "return_tokens": True, "samplers": ["top_k"]}).encode()
    req = urllib.request.Request(url + "/completion", data=body, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.loads(r.read().decode())
    return res.get("tokens", []), res.get("timings", {}).get("predicted_per_second"), res.get("timings", {}).get("prompt_n")


def tokenize(url: str, text: str) -> list[int]:
    req = urllib.request.Request(url + "/tokenize", data=json.dumps({"content": text}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())["tokens"]


REFS = "/root/di_work/gate_runs/olmoe_llama_ref.json"


def main() -> None:
    if sys.argv[1] == "llama":            # phase 1: only the llama-server is on the GPU
        url = sys.argv[2]
        prompts = [B.DEFAULT_PROMPT_IDS,
                   tokenize(url, "<|user|>\nWrite a haiku about autumn rain.\n<|assistant|>\n"),
                   tokenize(url, "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n")]
        refs = [llama_tokens(url, p) for p in prompts]
        json.dump({"prompts": prompts, "refs": refs}, open(REFS, "w"))
        print("llama.cpp:", [(len(t), round(tps or 0, 2), pn) for t, tps, pn in refs], flush=True)
        return
    saved = json.load(open(REFS))          # phase 2: the server is gone, our decoders load
    prompts, refs = saved["prompts"], saved["refs"]
    index = GGUFIndex(GGUF)
    spec = spec_from_gguf(index)
    t0 = time.perf_counter()
    weights, stack = B.load_model(index, spec, spec.block_count, torch.device("cuda"), dense_fp16=True)
    fused = B.fused_model(index, spec, weights, stack)
    torch.cuda.synchronize()
    print(f"loaded {spec.block_count} layers, top_k {spec.expert_used_count}, in {time.perf_counter() - t0:.1f} s, "
          f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    results = {}
    for mode in ("eager", "graph", "fused"):
        olmoe_packed.USE_WARP_GEMV = True
        if mode == "graph":
            step = B.GraphStep(weights, stack, spec, layers=spec.block_count, top_k=spec.expert_used_count, max_len=256)
        elif mode == "fused":
            step = B.FusedStep(fused, spec, layers=spec.block_count, top_k=spec.expert_used_count, max_len=256)
        else:
            step = B.ForwardStep(weights, stack, spec, layers=spec.block_count, top_k=spec.expert_used_count)
        B.run_once(step, prompts[0], new_tokens=4, measure_gpu=False, sleep_cycles=0)   # warm-up
        outs, rates = [], []
        for p in prompts:
            first, ids, step_ms, _, _ = B.run_once(step, p, new_tokens=N, measure_gpu=False, sleep_cycles=0)
            outs.append([first] + ids)
            rates.append(1e3 / sorted(step_ms[4:])[len(step_ms[4:]) // 2])
        results[mode] = outs
        print(f"{mode:5s}: median decode {min(rates):.1f}-{max(rates):.1f} tok/s", flush=True)
        del step
        torch.cuda.empty_cache()
    for i, p in enumerate(prompts):
        ref = refs[i][0]
        line = [f"prompt {i} ({len(p)} tok):"]
        for mode in ("eager", "graph", "fused"):
            ours = results[mode][i]
            k = next((n for n, (a, b) in enumerate(zip(ours, ref)) if a != b), min(len(ours), len(ref)))
            line.append(f"{mode} vs llama.cpp {k}/{min(len(ours), len(ref))}")
        line.append("eager==graph==fused: " + str(results["eager"][i] == results["graph"][i] == results["fused"][i]))
        print("  ".join(line), flush=True)
    print("text (fused, prompt 0):", repr(B.detokenize(index, results["fused"][0])[:200]))


if __name__ == "__main__":
    main()
