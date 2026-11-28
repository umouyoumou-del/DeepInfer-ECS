#!/bin/bash
# run_ncu.sh LOG KERNEL_REGEX SCRIPT [ARGS...]: Nsight Compute on one launch (clocks left alone)
LOG=$1; KR=$2; shift 2
cd /root/di_work/batch
export PYTHONPATH=/root/di_work/src
/usr/bin/ncu --clock-control none --kernel-name "regex:$KR" --launch-skip 1 --launch-count 1 \
  --section ComputeWorkloadAnalysis --section WarpStateStats --section SchedulerStats \
  --section MemoryWorkloadAnalysis --section LaunchStats --section Occupancy --section SpeedOfLight \
  --metrics sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor_op_hmma.sum,smsp__inst_executed.sum,sm__cycles_elapsed.avg \
  /opt/diq/venv/bin/python -B "$@" > "$LOG" 2>&1
echo "exit $?" >> "$LOG"
