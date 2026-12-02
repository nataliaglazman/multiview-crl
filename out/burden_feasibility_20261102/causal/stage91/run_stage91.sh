#!/bin/bash
# Stage 91 (rules in HANDOFF section 6, written 30 Nov before this script and any result): where is the quarter bank's
# section lost? No training. Export every source of stage 87's fifteen runs (GPU, after stage 90's part A), score them
# on the CPU, then the report (stage91.txt).
#   bash out/burden_feasibility_20261102/causal/stage91/run_stage91.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage91
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
T=${THREADS:-3}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export THREADS=$T
echo "$(date +%H:%M) export"
"$PY" "$D/section_readout.py" export "$S/exports" > "$S/logs/export.log" 2>&1
[ "$(ls "$S"/exports/*.npz | wc -l)" = 15 ] || { echo "export incomplete: see $S/logs/export.log"; exit 1; }
echo "$(date +%H:%M) score"
"$PY" "$D/section_readout.py" score "$S/scores.json" "$S"/exports/*.npz > "$S/logs/score.log" 2>&1
"$PY" "$D/section_readout.py" report "$S/scores.json" > "$S/stage91.txt" 2>&1
echo "$(date +%H:%M) done: $S/stage91.txt"
