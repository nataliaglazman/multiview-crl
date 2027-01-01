#!/bin/bash
# Stage 500's unit tests on the lab PC, inside a made-up checkout (whose folders lie as on the cluster).
S=$(cd "$(dirname "$0")" && pwd); W=${1:-/data/natalia/stage500_trial/world}; D=out/burden_feasibility_20261102
cd "$W/checkout" || exit 1
P=$(grep '^export PYTHONPATH=' "$S/check500.sh" | cut -d= -f2-); H=$S A=$D/adni
export PYTHONPATH=$(eval echo "$P") OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore S476_TRIAL=1
exec /home/ng24/miniconda3/envs/monai_env/bin/python "$S/test500.py"
