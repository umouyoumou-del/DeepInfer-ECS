#!/bin/sh
# The 39-needle suite at 10,000,000 tokens on the A2: streamed prefill, then batched answering.
# Resumable: run it again with the same arguments and it continues where it stopped.
# Pauses whenever another process on the GPU (qwenjev, ComfyUI) is busy (--yield).
# Usage: run_10m.sh NAME [extra needle_10m.py args]
set -u
NAME=$1; shift
R=/root/di_work/lc10m/runs
mkdir -p $R
(
    while true; do
        printf '%s mem_avail %s anon %s file %s swap_used %s gpu %s MiB util %s%% %sC %sMHz kv %s disk_free %s\n' \
            "$(date +%T)" \
            "$(awk '/MemAvailable/{printf "%.1fG", $2/1048576}' /proc/meminfo)" \
            "$(awk '/^AnonPages/{printf "%.1fG", $2/1048576}' /proc/meminfo)" \
            "$(awk '/^Cached:/{printf "%.1fG", $2/1048576}' /proc/meminfo)" \
            "$(free -m | awk '/Swap/{print $3"M"}')" \
            "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" \
            "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)" \
            "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)" \
            "$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits)" \
            "$(du -s --block-size=1G /root/di_work/lc10m/kv10m 2>/dev/null | cut -f1)G" \
            "$(df -h /root | awk 'NR==2{print $4}')"
        sleep 60
    done
) >> "$R/${NAME}_mem.log" 2>&1 &
MONITOR=$!
cd /root/di_work/lc10m/src || exit 1
export PYTHONPATH=/opt/diq/lc/pylibs:/root/di_work/lc10m/src
export PYTHONUNBUFFERED=1
echo "$(date '+%F %T') start: $*" >> "$R/$NAME.log"
/opt/diq/venv/bin/python -B scripts/needle_10m.py --phase all --tokens 10000000 --seed 11 \
    --kv-dir /root/di_work/lc10m/kv10m --encode-window 16384 --yield --out "$R/$NAME.json" "$@" \
    >> "$R/$NAME.log" 2>&1 < /dev/null
STATUS=$?
echo "$(date '+%F %T') exit $STATUS" >> "$R/$NAME.log"
kill "$MONITOR"
