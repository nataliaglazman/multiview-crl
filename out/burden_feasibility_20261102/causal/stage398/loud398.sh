#!/bin/bash
cd "$(dirname "$0")" || exit 1
T=1; . ./env398.sh
export CUDA_VISIBLE_DEVICES=""
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 19 "$PY" $S/loud398.py numbers && nice -n 19 "$PY" $S/loud398.py read
