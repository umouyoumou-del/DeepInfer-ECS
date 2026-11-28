#!/bin/bash
set -u
cd /root/di_work/spec || exit 1
export PYTHONUNBUFFERED=1
PY=/opt/diq/venv/bin/python
echo "=== margins at the divergences"; $PY spec_margin.py 530m_q4_0 1b_q4km
echo "=== synthetic acceptance (llama.cpp refuses it without a speculative context:"
echo "    'synthetic acceptance requires an initialized speculative decoding context')"
$PY spec_run.py synth 1.4 1 ngram-simple       # the n-gram drafter never fires on these prompts -> plain decode
$PY spec_run.py synth 1.4 1,2 draft /root/di_work/models/datadecide-530m-q4_0.gguf
grep -i -E 'synthetic acceptance:|draft acceptance' runs/synth_draft_L1.4_k1_server.log | sed 's/^[0-9.: ]*//' | head -3 | cut -c1-220
nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader
echo SYNTH-DONE
