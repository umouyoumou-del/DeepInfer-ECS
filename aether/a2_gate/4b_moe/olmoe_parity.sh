#!/bin/bash
set -u
M=/opt/diq/models/olmoe/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
OUT=/root/di_work/gate_runs
export LD_LIBRARY_PATH=/opt/llama/cudart:/opt/llama/llama-b12170
/opt/llama/llama-b12170/llama-server -m $M -ngl 99 -fa on --port 8461 -c 2048 -np 1 > $OUT/llama_olmoe_server.log 2>&1 &
SP=$!
for i in $(seq 240); do curl -s -m 2 http://127.0.0.1:8461/health 2>/dev/null | grep -q ok && break; sleep 1; done
cd /root/di_work/src
export PYTHONPATH=/root/di_work/src PYTHONUNBUFFERED=1
timeout 300 /opt/diq/venv/bin/python /root/di_work/olmoe_parity.py llama http://127.0.0.1:8461 2>&1 | grep -v Warning | cut -c1-260
kill $SP 2>/dev/null; wait $SP 2>/dev/null
sleep 2
timeout 900 /opt/diq/venv/bin/python /root/di_work/olmoe_parity.py ours 2>&1 | grep -v Warning | cut -c1-260
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader
echo OLMOE-DONE
