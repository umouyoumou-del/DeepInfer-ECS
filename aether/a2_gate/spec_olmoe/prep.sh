#!/bin/bash
set -u
cd /root/di_work/spec || exit 1
export PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=/opt/llama/cudart:/opt/llama/llama-b12170
PY=/opt/diq/venv/bin/python
M=/root/di_work/models
OLMOE=/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
mkdir -p runs
echo "=== sha256 vs mirror LFS oid"
want=$(curl -s -m 30 "https://hf-mirror.com/api/models/allenai/DataDecide-dclm-baseline-75p-dolma1.7-25p-530M?blobs=true" | $PY -c 'import json,sys; print([s["lfs"]["sha256"] for s in json.load(sys.stdin)["siblings"] if s["rfilename"]=="model.safetensors"][0])')
have=$(sha256sum $M/datadecide-530m/model.safetensors | cut -c1-64)
echo "want $want"; echo "have $have"; [ "$want" = "$have" ] || { echo SHA-MISMATCH; exit 1; }
echo "=== target (OLMoE alone, greedy reference)"; $PY spec_run.py target || exit 1
echo "=== convert"; $PY olmo_hf_to_gguf.py $M/datadecide-530m $OLMOE $M/datadecide-530m-f16.gguf || exit 1
echo "=== quantize Q4_0"
/opt/llama/llama-b12170/llama-quantize $M/datadecide-530m-f16.gguf $M/datadecide-530m-q4_0.gguf Q4_0 > runs/quantize_530m.log 2>&1
echo "rc=$?"; grep -i -E 'fallback|model size|quant size' runs/quantize_530m.log | sed 's/^.*llama_model_quantize_impl: //' | sort | uniq -c | head
ls -la $M/*.gguf | awk '{print $5, $9}'
echo "=== fp32 reference from OLMo's code"
$PY -c "import json; t=json.load(open('runs/target.json')); json.dump(t['prompts'][:3], open('runs/prompts3.json','w'))"
$PY olmo_ref.py $M/datadecide-530m runs/prompts3.json 24 runs/ref_530m.json 2>&1 | grep -v Warning
echo "=== llama.cpp greedy on the converted GGUFs"
$PY spec_run.py greedy $M/datadecide-530m-f16.gguf 530m_f16 24 3
$PY spec_run.py greedy $M/datadecide-530m-q4_0.gguf 530m_q4_0 24 3
echo "=== compare"; $PY compare_ref.py
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader
echo PREP-DONE
