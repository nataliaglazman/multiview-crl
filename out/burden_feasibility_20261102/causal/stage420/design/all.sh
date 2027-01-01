#!/bin/bash
cd "$(dirname "$0")"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
run() { nice -n 5 $PY look420.py $1 $2 $3 ${4:-} > d_$1_$2_$3_${4:-0}.json; }
run t1own 4 1 & run shared 4 2 .3 & wait
run t1own 4 1 .5 & run shared 16 1 & wait
echo ALL
