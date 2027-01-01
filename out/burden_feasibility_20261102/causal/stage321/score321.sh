#!/bin/bash
# Stage 321's scoring on the PC (rules: NOTES.md): waits while another scoring runs here, then a bundle per finished run
# (causal_bundle.py, unchanged) and score321.py -> scores.json, read.txt. wait321.sh starts it once every run is back.
#   bash out/burden_feasibility_20261102/causal/stage321/score321.sh
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage321
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|score[23][0-9][0-9]\.py|test302\.py|effect302\.py|read2[0-9][0-9]\.py'
while [ -z "${S321_NOWAIT:-}" ] && grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
    echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
done
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
mkdir -p $S/logs $S/bundles
OMP_NUM_THREADS=4 "$PY" $S/score321.py bundle > $S/logs/bundle.log 2>&1 || { echo "FAILED: bundles (see $S/logs/bundle.log)"; exit 1; }
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" $S/score321.py read --workers "${S321_WORKERS:-6}" > $S/logs/read.log 2>&1 \
    || { echo "FAILED: a gate, or the reading (see $S/read.txt and $S/logs/read.log)"; exit 1; }
echo "$(date '+%F %T') STAGE 321 SCORED"
