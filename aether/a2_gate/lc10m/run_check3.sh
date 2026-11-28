#!/bin/sh
# V3: threaded batched answering vs needle_complex.answer_questions on a 128K needle document
# (MK, 2H, VT; rounds capped at 3, answers at 512 tokens - the same caps for both sides).
R=/root/di_work/lc10m/runs
/root/di_work/lc10m/run_py.sh $R/answer_check_131072.log scripts/a2_answer_check.py --tokens 131072 --seed 11 \
    --questions 0,19,18 --rounds 3 --max-new 512 --encode-window 16384 \
    --kv-dir /root/di_work/lc10m/answer_kv --stage-vram-mib 160 --out $R/answer_check_131072.json
