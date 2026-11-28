#!/bin/bash
set -u
cd /root/di_work/spec || exit 1
export PYTHONUNBUFFERED=1
PY=/opt/diq/venv/bin/python
M=/root/di_work/models
D05=$M/datadecide-530m-q4_0.gguf
D1B=$M/olmo-1b-instruct/OLMo-1B-0724-Instruct-hf.Q4_K_M.gguf
echo "=== tau (teacher forcing)"
$PY spec_run.py tau $D05 530m_q4_0 || exit 1
$PY spec_run.py tau $D1B 1b_q4km || exit 1
echo "=== end to end, llama.cpp draft-simple, fixed k"
$PY spec_run.py e2e $D05 530m_q4_0 0,1,2,3,4 || exit 1
$PY spec_run.py e2e $D1B 1b_q4km 1,2,3 || exit 1
nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader
echo TAU-E2E-DONE
