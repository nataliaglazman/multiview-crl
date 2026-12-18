#!/bin/bash
# Stage 261's made-up tests on the PC, all four parts (about 8 workers, at priority NICE; no ADNI data). Each part writes test_<part>.log.
#   bash run_test261.sh OUT_DIR      (OUT_DIR: a new folder, under 1 GB, removed by the parts that use it)
cd "$(dirname "$0")" || exit 1
OUT=${1:?OUT_DIR}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
echo $$ > test.pid
part() {
    local name=$1 jobs=$2; shift 2
    JOBS=$jobs taskset -c 0-15 nice -n "${NICE:-0}" /home/ng24/miniconda3/envs/monai_env/bin/python test_score261.py "$name" "$@" > "test_$name.log" 2>&1
}
rm -f test_{basics,sanity,noise,standin}.log
part basics 1
part sanity 1 &
part noise 3 "$OUT/noise" &
part standin 4 "$OUT/standin" &
wait
grep -h "PASSES with" test_*.log
[ "$(grep -hc "PASSES with" test_*.log | paste -sd+ | bc)" = 4 ] && rm -rf "${OUT:?}" && rm -f test.pid
exit 0
