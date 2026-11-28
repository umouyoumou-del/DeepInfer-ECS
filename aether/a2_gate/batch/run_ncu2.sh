#!/bin/bash
# run_ncu2.sh LOG KERNEL_REGEX COUNT SCRIPT [ARGS...]: warp stall reasons of COUNT launches (clocks left alone)
LOG=$1; KR=$2; CNT=$3; shift 3
cd /root/di_work/batch
export PYTHONPATH=/root/di_work/src
/usr/bin/ncu --clock-control none --kernel-name "regex:$KR" --launch-skip 1 --launch-count "$CNT" \
  --metrics "regex:smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,gpu__time_duration.sum" \
  /opt/diq/venv/bin/python -B "$@" > "$LOG" 2>&1
echo "exit $?" >> "$LOG"
