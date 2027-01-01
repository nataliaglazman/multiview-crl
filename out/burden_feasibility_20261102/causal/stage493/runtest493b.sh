#!/bin/bash
# Stage 493, part 2: its unit tests on the lab PC, inside the made-up checkout (whose folders lie as on the cluster).
S=$(cd "$(dirname "$0")" && pwd); W=${1:-/data/natalia/stage493_trial/world}; D=out/burden_feasibility_20261102
cd "$W/checkout" || exit 1
P=$(grep '^export PYTHONPATH=' "$S/score493b.sh" | cut -d= -f2-); H=$S A=$D/adni
export PYTHONPATH=$(eval echo "$P") OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
exec /home/ng24/miniconda3/envs/monai_env/bin/python "$S/test493b.py"
