#!/bin/bash
# Greedy parity of the DeepInfer fast path vs llama.cpp on Qwen3.5-4B (temporary llama-server on :8461, then stopped).
set -u
M=/opt/diq/models/Qwen3.5-4B-Q4_K_M.gguf
META=/opt/diq/meta/qwen35-4b
OUT=/root/di_work/gate_runs
export LD_LIBRARY_PATH=/opt/llama/cudart:/opt/llama/llama-b12170
/opt/llama/llama-b12170/llama-server -m $M -ngl 99 -fa on --port 8461 -c 4096 -np 1 > $OUT/llama4b_server.log 2>&1 &
SP=$!
for i in $(seq 120); do
  curl -s -m 2 http://127.0.0.1:8461/health 2>/dev/null | grep -q ok && break
  sleep 1
done
cd /root/di_work/src
export PYTHONPATH=/root/di_work/src:/root/di_work/pylib TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1
timeout 300 /opt/diq/venv/bin/python /root/di_work/ref_compare.py llama --url http://127.0.0.1:8461 --out $OUT/ref4b.json --n 48 2>&1 | grep -v Warning | cut -c1-200
kill $SP; wait $SP 2>/dev/null
sleep 2
timeout 400 /opt/diq/venv/bin/python /root/di_work/ref_compare.py deepinfer $M --meta $META --ref $OUT/ref4b.json --n 48 --ctx 4096 --chunk 512 --bench-pos 16 2048 2>&1 | grep -v -e Warning -e from_numpy | cut -c1-220
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader
echo PARITY4B-DONE
