#!/bin/bash
# Stage 295's scoring on the PC (rules in causal/stage295/NOTES.md): waits while another scoring runs here, then a
# bundle per finished run (causal_bundle.py, unchanged) and score295.py read -> run/read.txt. wait295.sh starts it
# once every run is back; it can also be run by hand.
#   bash out/burden_feasibility_20261102/causal/stage295/score295.sh
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
PY=$HOME/miniconda3/envs/monai_env/bin/python
TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py|score30[0-9]\.py|test302\.py|wr302\.py|effect302\.py|read286\.py|read293\.py|rules293\.py'
while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
    echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
done
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
mkdir -p $S/logs $S/run
# Gate G3 (the fourth amendment): Run:ai's logs of the runs finished under stage 301's copy, against their earlier logs.
$PY -I $S/copy295.py > $S/logs/copy_check.log 2>&1 || { echo "FAILED: the copy check (see $S/logs/copy_check.log)"; exit 1; }
OMP_NUM_THREADS=4 $PY $S/score295.py bundle > $S/logs/bundle.log 2>&1 || { echo "FAILED: bundle (see $S/logs/bundle.log)"; exit 1; }
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $S/score295.py read --workers 6 > $S/logs/read.log 2>&1 \
    || { echo "FAILED: read (see $S/logs/read.log)"; exit 1; }
echo "$(date '+%F %T') STAGE 295 SCORED"
