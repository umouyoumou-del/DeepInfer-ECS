"""OLMoE alone: top-2 log-probs at the positions where speculative runs left the target-only greedy text."""
import json
import sys

sys.path.insert(0, "/root/di_work/spec")
from spec_run import OLMOE, N_NEW, Server, load, post, save  # noqa: E402

tgt = load("target")
spots = {}
for name in sys.argv[1:]:
    for rec in load(f"e2e_{name}"):
        for i, d in enumerate(rec["first_diff"]):
            if d is not None:
                spots.setdefault(i, set()).add(d)
out = {}
with Server(OLMOE, log="margin_server"):
    for i in sorted(spots):
        res = post("/completion", {"prompt": tgt["prompts"][i], "n_predict": N_NEW, "temperature": 0.0, "top_k": 1,
                                   "samplers": ["top_k"], "cache_prompt": False, "return_tokens": True, "n_probs": 2})
        assert res["tokens"] == tgt["seqs"][i], "target-only greedy is not reproducible"
        probs = res["completion_probabilities"]
        for d in sorted(spots[i]):
            top = probs[d]["top_logprobs"]
            gap = top[0]["logprob"] - top[1]["logprob"]
            out[f"{i}:{d}"] = {"top": [(t["id"], t["token"], t["logprob"]) for t in top], "gap": gap}
            print(f"prompt {i} ({tgt['domains'][i]}) token {d}: top-2 {[(t['token'], round(t['logprob'], 4)) for t in top]}"
                  f" -> gap {gap:.4f} nats")
save("margins", out)
