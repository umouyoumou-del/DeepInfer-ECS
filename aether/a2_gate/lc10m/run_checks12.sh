#!/bin/sh
# V1 (streamed prefill bytes + resume) then V2 (batched locate vs locate), on the A2, after the staging fix.
R=/root/di_work/lc10m/runs
mv $R/stream_check_131072.log $R/stream_check_131072_before_fix.log 2>/dev/null
mv $R/stream_check_131072.json $R/stream_check_131072_before_fix.json 2>/dev/null
/root/di_work/lc10m/run_py.sh $R/stream_check_131072.log scripts/a2_stream_check.py --tokens 131072 --split 49152 \
    --encode-window 16384 --kv-dir /root/di_work/lc10m/check_kv --out $R/stream_check_131072.json
/root/di_work/lc10m/run_py.sh $R/locate_check_131072.log scripts/a2_locate_check.py --tokens 131072 \
    --encode-window 16384 --kv-dir /root/di_work/lc10m/check_kv --stage-gpu-slots 70000 --out $R/locate_check_131072.json
