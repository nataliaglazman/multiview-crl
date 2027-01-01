#!/bin/bash
# Stage 300's scoring on the PC (rules in causal/stage300/NOTES.md, written 21 Dec 18:49 before any code or result):
# read300.py (the blocks, E's regional code and its floor, gate G), then rules300.py. "early" reads seed 166 alone
# (described only); "full" reads all five seeds. Waits while another stage's scoring runs on the PC (reports thrash
# when run side by side).
#   bash out/burden_feasibility_20261102/causal/stage300/score300.sh early|full
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage300
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
mode=${1:?usage: score300.sh early|full}
TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py|read286\.py|read293\.py|rules28[0-9]\.py'
while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
    echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
done
mkdir -p $S/run
case $mode in
early)
    echo "$(date '+%F %T') reading seed 166"
    $PY $S/read300.py $S/run/reads_early.json --seeds 166 || { echo "FAILED: read300.py (early)"; exit 1; }
    $PY $S/rules300.py $S/run/reads_early.json --early --json $S/run/rules_early.json > $S/run/rules_early.txt \
        || { echo "FAILED: rules300.py (early)"; exit 1; }
    echo "$(date '+%F %T') EARLY SCORED" ;;
full)
    echo "$(date '+%F %T') reading all five seeds"
    $PY $S/read300.py $S/run/reads.json || { echo "FAILED: read300.py"; exit 1; }
    $PY $S/rules300.py $S/run/reads.json --json $S/run/rules.json > $S/run/rules.txt || { echo "FAILED: rules300.py"; exit 1; }
    echo "$(date '+%F %T') SCORED" ;;
*) echo "usage: score300.sh early|full"; exit 2 ;;
esac
