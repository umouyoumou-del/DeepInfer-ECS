"""Analysis of the A2 experiment «OLMoE-1B-7B (Q4) + 0.5B draft + speculative decoding, τ≈1.4».

Reads the raw run files in runs/ (copied from /root/di_work/spec/runs on the A2) and prints every table of
PORTING_STATUS.md chapter 八.  The plan's cost model is not re-typed here: deepinfer/engine/draft_policy.py is loaded
from its source file and called with its own constants (and, for comparison, with the constants measured on the A2).
"""
import importlib.util
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
EXPERT_SHARE = 465.0 / 706.4  # OLMoE GGUF: 8-of-64 expert bytes / all bytes read per token (dense 241.4 MiB)


def load(name):
    return json.load(open(os.path.join(RUNS, name)))


def jsonl(name):
    return [json.loads(line) for line in open(os.path.join(RUNS, name))]


spec = importlib.util.spec_from_file_location("draft_policy", os.path.join(REPO, "deepinfer", "engine", "draft_policy.py"))
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)

tgt = load("target.json")
lens = [len(s) for s in tgt["seqs"]]


def bench(name):
    out = {}
    for r in jsonl(name):
        if r["n_prompt"]:
            out[f"pp{r['n_prompt']}"] = r["avg_ns"] / 1e6
        else:
            out[f"tg{r['n_gen']}"] = r["avg_ns"] / 1e6 / r["n_gen"]
    return out


olmoe = {**bench("bench_olmoe_pp.jsonl"), **bench("bench_olmoe_tg.jsonl")}
d05, d05f, d1b = bench("bench_530m_q4_0.jsonl"), bench("bench_530m_f16.jsonl"), bench("bench_1b.jsonl")
t_T = olmoe["tg64"]
di = load("deepinfer_verify.json")
di_T = di["decode_ms"]
di_V = {int(k): v["gpu_ms"] for k, v in di["prefill_curve"].items()}
union = {int(k): v for k, v in di["union"].items()}

print("## costs (llama.cpp b12170, A2 @ 997 MHz)")
print(f"OLMoE decode {t_T:.2f} ms/token ({1e3 / t_T:.1f} tok/s); DeepInfer fused decode {di_T:.2f} ms ({1e3 / di_T:.1f} tok/s)")
for name, b, mib in (("530M Q4_0", d05, 353), ("530M F16", d05f, 1140), ("1B-Instruct Q4_K_M", d1b, 753)):
    print(f"draft {name:20s} {mib:5d} MiB  {b['tg64']:6.2f} ms/token = {b['tg64'] / t_T:.2f} of an OLMoE step")

print("\n## verify pass of T tokens")
print("| T | llama.cpp ms | ×step | DeepInfer ms | ×step | distinct experts/layer | uniform | bytes model ×step |")
for T in range(1, 10):
    ll = olmoe.get(f"pp{T}")
    u = union[T]["mean"]
    model = (1 - EXPERT_SHARE) + EXPERT_SHARE * u / 8
    print(f"| {T} | {ll:.2f} | {ll / t_T:.2f} | {di_V[T]:.2f} | {di_V[T] / di_T:.2f} | {u:.2f} | {union[T]['uniform']:.2f} | {model:.2f} |")


def tau_sim(match, k):
    """Greedy speculative decoding replayed on the target's own greedy text: from position 1 on (token 0 comes from
    the prompt pass), each cycle accepts min(match, k) draft tokens and emits them plus one token of the target."""
    emitted = cycles = 0
    for m, n in zip(match, lens):
        p = 1
        while p < n:
            e = min(min(m[p], k) + 1, n - p)
            p += e
            emitted += e
            cycles += 1
    return emitted / cycles


def alphas(match, upto=6):
    flat = [m[p] for m, n in zip(match, lens) for p in range(1, n - upto)]
    out, prev = [], len(flat)
    for j in range(1, upto + 1):
        hit = sum(x >= j for x in flat)
        out.append(hit / prev if prev else 0.0)
        prev = hit
    return out


print("\n## τ by teacher forcing (6 prompts × 128 tokens, positions 1..127)")
taus = {}
for name, label in (("tau_530m_q4_0.json", "530M Q4_0"), ("tau_1b_q4km.json", "1B-Instruct")):
    match = load(name)["match"]
    taus[label] = {k: tau_sim(match, k) for k in range(1, 9)}
    a = alphas(match)
    by_dom = {}
    for dom, m, n in zip(tgt["domains"], match, lens):
        by_dom.setdefault(dom, []).append(sum(x >= 1 for x in m[1:n]) / (n - 1))
    print(f"{label:12s} τ(k=1..6) = {[round(taus[label][k], 3) for k in range(1, 7)]}  per-position α_j = "
          f"{[round(x, 3) for x in a]}")
    print(f"{'':12s} P(first draft token right) by domain: {[(d, round(statistics.mean(v), 3)) for d, v in by_dom.items()]}")

print("\n## end to end, llama.cpp draft-simple, fixed k, greedy")
print("| draft | k | τ (server) | tok/s | ×plain | identical | cycle ms | ideal cycle ms | overhead ms |")
plain = None
for name, label, b in (("e2e_530m_q4_0.json", "530M Q4_0", d05), ("e2e_1b_q4km.json", "1B-Instruct", d1b)):
    for r in load(name):
        if r["k"] == 0:
            plain = r["tps"]
            print(f"| (none) | 0 | 1 | {r['tps']:.2f} | 1.00 | {sum(r['identical'])}/6 | {1e3 / r['tps']:.2f} | — | — |")
            continue
        k, tau = r["k"], r["tau_server"]
        cycle = tau / r["tps"] * 1e3
        ideal = k * b["tg64"] + olmoe[f"pp{k + 1}"]
        print(f"| {label} | {k} | {tau:.3f} | {r['tps']:.2f} | {r['tps'] / plain:.2f} | {sum(r['identical'])}/6 | "
              f"{cycle:.1f} | {ideal:.1f} | {cycle - ideal:.1f} |")
for r in load("synth_draft_L1.4.json"):
    print(f"| 530M, synthetic τ=1.4 | {r['k']} | {r['tau_server']:.3f} | {r['tps']:.2f} | {r['tps'] / plain:.2f} | (n/a) | "
          f"{r['tau_server'] / r['tps'] * 1e3:.1f} | {r['k'] * d05['tg64'] + olmoe[f'pp{r['k'] + 1}']:.1f} | — |")
m = load("margins.json")
print("divergences from the target-only text (top-2 log-prob gap of the TARGET there):",
      {k: round(v["gap"], 4) for k, v in m.items()})


def alpha_for(tau, k):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if policy.tau_of(mid, k) < tau:
            lo = mid
        else:
            hi = mid
    return hi


print("\n## break-even: τ (and α in the per-position decay model) needed to match plain decode")
print("| engine / draft | k=1 | k=2 | k=3 | k=4 |")
rows = [("llama.cpp + 530M (bench costs)", t_T, lambda k: k * d05["tg64"] + olmoe[f"pp{k + 1}"]),
        ("llama.cpp + 1B (bench costs)", t_T, lambda k: k * d1b["tg64"] + olmoe[f"pp{k + 1}"]),
        ("llama.cpp + free draft (n-gram)", t_T, lambda k: olmoe[f"pp{k + 1}"]),
        ("DeepInfer + 530M-cost draft", di_T, lambda k: k * d05["tg64"] + di_V[k + 1]),
        ("DeepInfer + free draft", di_T, lambda k: di_V[k + 1])]
for label, base, cost in rows:
    cells = []
    for k in range(1, 5):
        need = cost(k) / base
        cells.append(f"τ≥{need:.2f}" + (f" (α≥{alpha_for(need, k):.2f})" if need <= policy.tau_of(1.0, k) else " (impossible)"))
    print(f"| {label} | " + " | ".join(cells) + " |")
print("τ≈1.4 at k=1 (the experiment's premise):",
      {label: round(1.4 / cost(1) * 1e3, 1) for label, base, cost in rows}, "tok/s vs plain",
      {"llama.cpp": round(1e3 / t_T, 1), "DeepInfer": round(1e3 / di_T, 1)})

print("\n## the plan's model (draft_policy.py: VERIFY_GROWTH=%.2f, DRAFT_STEP_MS=%.2f) vs measured, 530M, T_base=%.2f"
      % (policy.VERIFY_GROWTH, policy.DRAFT_STEP_MS, t_T))
a1 = alphas(load("tau_530m_q4_0.json")["match"])[0]
e2e = {r["k"]: r for r in load("e2e_530m_q4_0.json")}
print(f"α measured = {a1:.3f}; select_tier(GENERAL, α, cap_hit=False) = "
      f"{policy.TIER_NAMES[policy.select_tier(policy.DOMAIN_GENERAL, a1, False)]}; best_k(α, cap=8, T_base) = "
      f"{policy.best_k(a1, 8, t_T)}")
print("| k | plan step ms | measured cycle ms | plan tok/s | measured tok/s |")
for k in range(1, 5):
    print(f"| {k} | {policy.p_step_ms(k, t_T):.2f} | {e2e[k]['tau_server'] / e2e[k]['tps'] * 1e3:.1f} | "
          f"{policy.tps(a1, k, t_T):.1f} | {e2e[k]['tps']:.1f} |")
g_fit = statistics.mean((olmoe[f"pp{k + 1}"] / t_T - 1) / k for k in range(1, 5))
c_fit = d05["tg64"]
best_cal = max(range(1, 9), key=lambda k: policy.tau_of(a1, k) / policy.p_step_ms(k, t_T, g_fit, c_fit))
cal = policy.tau_of(a1, best_cal) / policy.p_step_ms(best_cal, t_T, g_fit, c_fit) * 1e3
print(f"A2-calibrated constants: growth {g_fit:.3f} per drafted token (mean over k=1..4), c {c_fit:.2f} ms -> best k "
      f"{best_cal}, {cal:.1f} tok/s < plain {1e3 / t_T:.1f}: the policy keeps drafting (best_k >= 1, select_tier "
      f"only checks α >= MIN_ALPHA={policy.MIN_ALPHA})")
