#!/bin/sh
# Locate kernel launch settings (time + bitwise agreement), then expert transfer paths with a
# moe_prefill repeatability stress (after the staging fix).
R=/root/di_work/lc10m/runs
/root/di_work/lc10m/run_py.sh $R/locate_tune.log scripts/a2_locate_tune.py --slots 524288 --tokens 17,274 --out $R/locate_tune.json
/root/di_work/lc10m/run_py.sh $R/expert_bench.log scripts/a2_expert_bench.py --layers 1,13,26 --stress 8
