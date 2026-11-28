#!/bin/sh
# run_py.sh LOG SCRIPT [ARGS...]: one A2 job with the long-context tree on the path; output to LOG.
LOG=$1; shift
SCRIPT=$1; shift
cd /root/di_work/lc10m/src || exit 1
export PYTHONPATH=/opt/diq/lc/pylibs:/root/di_work/lc10m/src
export PYTHONUNBUFFERED=1
exec /opt/diq/venv/bin/python -B "$SCRIPT" "$@" > "$LOG" 2>&1 < /dev/null
