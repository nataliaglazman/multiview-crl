#!/bin/bash
# bash runtest.sh WORK: stage 464's training tests on made-up scans, processor only, 4 threads
S=$(cd "$(dirname "$0")" && pwd); cd "$S/../../../.." || exit 1
export REST=$S/../stage90:$S/../..:$PWD/out/regional_pilot_20261028/shim:$PWD
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
mkdir -p "$1/bin"; cp "$S/../stage301/det301.py" "$1/bin/"
PYTHONPATH=$S:$S/../stage427:$S/../stage415:$REST /home/ng24/miniconda3/envs/monai_env/bin/python "$S/test464.py" "$1/work"
