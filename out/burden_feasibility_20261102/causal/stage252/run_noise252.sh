#!/bin/bash
# Stage 252's margin check on the PC (synthetic only; rules in NOTES.md): 120 runs, 6 workers, one thread each. It saves
# every 24 runs and picks up where it stopped if started again. Writes its PID to noise.pid.
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage252
echo $$ > "$S/noise.pid"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
/home/ng24/miniconda3/envs/monai_env/bin/python "$S/noise252.py" run "$S/noise252.json" --runs 120 --jobs 6 \
    && echo "NOISE DONE $(date '+%F %T')"
