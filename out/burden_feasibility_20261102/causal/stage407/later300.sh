#!/bin/bash
. "$(dirname "$0")/env407.sh"; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until grep -q "DRAWN main" $S/more_main.log; do pgrep -f 'more407.py main' > /dev/null || exit 1; sleep 3; done
for w in s302a s283h; do $PY $S/more407.py $w /data/natalia/stage407/out_$w /data/natalia/stage407/out300_$w 5 > $S/more_$w.log 2>&1 || exit 1; done
