"""Cross-phase comparison of gate_check.py outputs (all token lists compared as exact integer lists)."""
import json
import sys
from pathlib import Path

runs = {n: json.load(open(Path(sys.argv[1]) / f"{n}.json", encoding="utf-8"))
        for n in ("orig", "auto_before_rngfix", "auto", "off", "on", "auto_hog")}
key = lambda r: (r["prompt"], r["setting"])
ref = {key(r): r["plain"] for r in runs["orig"]["results"]}
ok = True
print("run                 has_mtp  embed_host kv_q8  free_after  gate")
for n, d in runs.items():
    print(f"{n:20s} {str(d['has_mtp']):7s} {str(d['embed_on_host']):10s} {str(d['kv_q8']):6s} "
          f"{d['free_after_load'] / 2**20:7.0f} MiB  {d['gate'].get('reason', '')[:70]}")
print()
total_tokens = 0
for n, d in runs.items():
    plain_same = spec_eq = cmp = 0
    for r in d["results"]:
        cmp += 1
        total_tokens += len(r["plain"]) + len(r["spec"])
        plain_same += r["plain"] == ref[key(r)]
        spec_eq += r["spec"] == r["plain"]
    greedy_eq = sum(r["spec"] == r["plain"] for r in d["results"] if r["setting"] == "greedy")
    sample_eq = sum(r["spec"] == r["plain"] for r in d["results"] if r["setting"] == "sample")
    print(f"{n:20s} plain == orig plain: {plain_same}/{cmp}   spec == plain: greedy {greedy_eq}/4, sample {sample_eq}/4")
    if plain_same != cmp:
        ok = False
    if n not in ("orig", "auto_before_rngfix") and spec_eq != cmp:
        ok = False
# greedy speculative tokens must also match the original speculative tokens exactly
for n in ("auto_before_rngfix", "auto", "on"):
    same = sum(r["spec"] == o["spec"] for r, o in zip(runs[n]["results"], runs["orig"]["results"]) if r["setting"] == "greedy")
    print(f"{n:20s} greedy spec == orig greedy spec: {same}/4")
    ok &= same == 4
print(f"\ntokens compared: {total_tokens}; verdict: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
