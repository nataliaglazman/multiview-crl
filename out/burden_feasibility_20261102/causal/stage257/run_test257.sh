#!/bin/bash
# Stage 257's stand-in tests on the PC, all five parts side by side (about 16 workers, one GPU for nets; no ADNI data).
# Each part writes test_<part>.log.
#   bash run_test257.sh OUT_DIR WORLD235 WORLDS243 REPORTS247      (OUT_DIR: new folder, about 2.5 GB, removed at the end)
cd "$(dirname "$0")" || exit 1
OUT=$1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
echo $$ > test.pid
part() {
    local name=$1 jobs=$2; shift 2
    JOBS=$jobs /home/ng24/miniconda3/envs/monai_env/bin/python test_score257.py "$name" "$@" 2>&1 \
        | grep --line-buffered -v "skip connect id" > "test_$name.log"
}
rm -f test_{basics,worlds,codes,fine,nets}.log
part basics 1
part worlds 2 &
part codes 3 "$OUT/codes" "$2" &
part fine 6 "$OUT/fine" "$3" "$4" &
part nets 4 "$OUT/nets" &
wait
grep -h "PASSES with" test_*.log
[ "$(grep -hc "PASSES with" test_*.log | paste -sd+ | bc)" = 5 ] && rm -rf "${OUT:?}" && rm -f test.pid
