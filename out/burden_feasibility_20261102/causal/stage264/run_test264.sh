#!/bin/bash
# Stage 264's made-up tests on the PC, both parts (no ADNI data). Each part writes test_<part>.log.
#   bash run_test264.sh OUT_DIR      (OUT_DIR: a new folder, removed by the standin part when it passes)
cd "$(dirname "$0")" || exit 1
OUT=${1:?OUT_DIR}
REPO=$(cd ../../../.. && pwd)
D=$REPO/out/burden_feasibility_20261102
export PYTHONPATH=$D/causal/stage264:$D/causal/stage257:$D/causal/stage254:$D/causal/stage221:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
echo $$ > test.pid
part() {
    local name=$1; shift
    JOBS=${JOBS:-3} taskset -c 0-15 /home/ng24/miniconda3/envs/monai_env/bin/python test_score264.py "$name" "$@" > "test_$name.log" 2>&1
}
rm -f test_{basics,standin}.log
part basics
part standin "$OUT"
grep -h "PASSES with" test_*.log
rm -f test.pid
exit 0
