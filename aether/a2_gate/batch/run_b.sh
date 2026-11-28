#!/bin/sh
# run_b.sh LOG SCRIPT [ARGS...]: one A2 job against the fast-path tree (/root/di_work/src); output to LOG.
LOG=$1; shift
SCRIPT=$1; shift
cd /root/di_work/batch || exit 1
export PYTHONPATH=/root/di_work/src
export PYTHONUNBUFFERED=1
exec /opt/diq/venv/bin/python -B "$SCRIPT" "$@" > "$LOG" 2>&1 < /dev/null
