#!/bin/bash
set -u
cd /root/di_work/spec || exit 1
export LD_LIBRARY_PATH=/opt/llama/cudart:/opt/llama/llama-b12170
PY=/opt/diq/venv/bin/python
B=/opt/llama/llama-b12170/llama-bench
M=/root/di_work/models
OLMOE=/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
D1B=$M/olmo-1b-instruct/OLMo-1B-0724-Instruct-hf.Q4_K_M.gguf
echo "=== 1B download + tokenizer vs OLMoE"
cat $M/dl_1b.log; ls -la $D1B | awk '{print $5}'
want=$(curl -s -m 30 "https://hf-mirror.com/api/models/mradermacher/OLMo-1B-0724-Instruct-hf-GGUF?blobs=true" | $PY -c 'import json,sys; print([s["lfs"]["sha256"] for s in json.load(sys.stdin)["siblings"] if s["rfilename"]=="OLMo-1B-0724-Instruct-hf.Q4_K_M.gguf"][0])')
have=$(sha256sum $D1B | cut -c1-64); [ "$want" = "$have" ] && echo "sha256 ok $have" || { echo "SHA-MISMATCH want $want have $have"; exit 1; }
$PY /root/di_work/vocab_dump.py $D1B runs/vocab_1b.json | head -2 | cut -c1-400
$PY - <<'PY'
import json
a = json.load(open("/root/di_work/gate_runs/vocab_olmoe.json")); b = json.load(open("runs/vocab_1b.json"))
n = min(len(a["tokens"]), len(b["tokens"]))
d = [(i, a["tokens"][i], b["tokens"][i]) for i in range(n) if a["tokens"][i] != b["tokens"][i]]
print("1B vs OLMoE: tokens", len(a["tokens"]), len(b["tokens"]), "mismatching ids", len(d), d[:6], "merges equal", a["merges"] == b["merges"])
for k in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.pre"):
    print(f"  {k}: olmoe {a['meta'][k]}  1b {b['meta'][k]}")
PY
echo "=== llama-bench (jsonl)"
$B -m $OLMOE -ngl 99 -fa 1 -p 1,2,3,4,5,6,7,8,9 -n 0 -r 5 -o jsonl 2>/dev/null > runs/bench_olmoe_pp.jsonl; echo "olmoe pp rc=$?"
$B -m $OLMOE -ngl 99 -fa 1 -p 0 -n 64 -r 3 -o jsonl 2>/dev/null > runs/bench_olmoe_tg.jsonl; echo "olmoe tg rc=$?"
$B -m $M/datadecide-530m-q4_0.gguf -ngl 99 -fa 0 -p 1,2,3,5,9 -n 64 -r 3 -o jsonl 2>/dev/null > runs/bench_530m_q4_0.jsonl; echo "530m q4_0 rc=$?"
$B -m $M/datadecide-530m-f16.gguf -ngl 99 -fa 0 -p 0 -n 64 -r 3 -o jsonl 2>/dev/null > runs/bench_530m_f16.jsonl; echo "530m f16 rc=$?"
$B -m $D1B -ngl 99 -fa 1 -p 1,2,3,5,9 -n 64 -r 3 -o jsonl 2>/dev/null > runs/bench_1b.jsonl; echo "1b rc=$?"
$PY - <<'PY'
import json
for f in ("bench_olmoe_pp", "bench_olmoe_tg", "bench_530m_q4_0", "bench_530m_f16", "bench_1b"):
    for line in open(f"runs/{f}.jsonl"):
        r = json.loads(line)
        T = r["n_prompt"] or r["n_gen"]
        kind = "pp" if r["n_prompt"] else "tg"
        ms = r["avg_ns"] / 1e6 / (1 if kind == "pp" else r["n_gen"])
        print(f"{f:16s} {kind}{T:<3d} {ms:7.2f} ms per {'pass' if kind == 'pp' else 'token'}  ({r['avg_ts']:.1f} t/s, sd {r['stddev_ts']:.1f})  {r['model_type']} {r['model_size'] / 2**20:.0f} MiB")
PY
nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader
echo BENCH-DONE
