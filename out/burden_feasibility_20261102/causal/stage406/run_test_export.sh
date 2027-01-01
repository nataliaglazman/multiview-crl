#!/bin/bash
# bash run_test_export.sh WORK
cd "$(dirname "$0")/../../../.." || exit 1
C=$PWD/out/burden_feasibility_20261102/causal D=$PWD/out/burden_feasibility_20261102 P=
for s in 406 400 384 313 367 330 256 252 235 225 223 221 218 214 213 212 190 179 156 90; do P=$P$C/stage$s:; done
export PYTHONPATH=$P$D:$PWD/out/regional_pilot_20261028/shim:$PWD PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
/home/ng24/miniconda3/envs/monai_env/bin/python "$C/stage406/test_export406.py" /data/natalia/stage384_trial/adni "$@"
