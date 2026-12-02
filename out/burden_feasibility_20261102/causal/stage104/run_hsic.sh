#!/bin/bash
# Stage 104 B (rules in HANDOFF section 6, written before any of its fits): arms B1 (lambda1) and B2 (10 lambda1) in
# parallel on the GPU, then the verdict over both. Calibration and the lambda = 0 code check ran first (17:33-17:37).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage104
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date +%H:%M) arms start"
nice -n 10 "$PY" "$S/hsic_chart.py" arm B1 1 2>&1 | grep -v Warning > "$S/hsic_b1.txt" &
nice -n 10 "$PY" "$S/hsic_chart.py" arm B2 10 2>&1 | grep -v Warning > "$S/hsic_b2.txt" &
wait
echo "$(date +%H:%M) arms done"
"$PY" "$S/hsic_chart.py" verdict 2>&1 | grep -v Warning | tee "$S/hsic_verdict.txt"
