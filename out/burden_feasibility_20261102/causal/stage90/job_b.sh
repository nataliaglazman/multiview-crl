#!/bin/bash
# Stage 90 B inside one Run:ai A100 (rules in HANDOFF section 6, written 30 Nov before this script and any result).
# Copied to out/burden_feasibility_20261102/stage90/ on the cluster with the PC's adni_width.py, chart_check.py,
# panel_check.py and pool_check.py (the checkout lacks them; its own warm.py and code_audit.py load the runs).
# Everything stays on the cluster in adni/stage90/. Only the aggregate reports (chart and score JSONs, b.txt, logs)
# are copied back; the exports' per-subject codes are not.
#   1. export: each view's code of the two 24-unit ADNI runs for every split, the gauge recomputed (no training)
#   2. charts: every width from 2 to s - 1, 5 restarts, certificates; four processes (two codes x even/odd widths)
#   3. the cross-seed score between the two codes (beside the charts)
#   4. the readings: b.txt
#   bash out/burden_feasibility_20261102/stage90/job_b.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage90
RUNS="adni_predict1_c24_20k adni_predict1_c24_20k_s1"
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 90 B on $(hostname)"
paths=()
codes=()
for run in $RUNS; do
    grep -qE '^(TEST|DONE)' "$A/logs/$run.log" || { echo "$run has not finished"; exit 1; }
    paths+=("$A/runs/$run")
    codes+=("$run=$O/exports/$run.npz")
done

threads 8
python "$D/stage90/adni_width.py" export "$O/exports" "${paths[@]}"
echo "$(date '+%F %T') exported"

threads 3
for run in $RUNS; do
    for first in 2 3; do
        half=$([ "$first" = 2 ] && echo even || echo odd)
        # shellcheck disable=SC2046
        python "$D/stage90/adni_width.py" chart "$O/chart_${run}_$half.json" "$O/exports/$run.npz" \
            --units $(seq "$first" 2 23) > "$O/logs/chart_${run}_$half.log" 2>&1 &
    done
done
python "$D/stage90/adni_width.py" score "$O/score_b.json" --codes "${codes[@]}" > "$O/logs/score_b.log" 2>&1
echo "$(date '+%F %T') scored"
wait
for run in $RUNS; do
    for half in even odd; do
        [ -f "$O/chart_${run}_$half.json" ] || { echo "chart $run $half failed:"; tail -5 "$O/logs/chart_${run}_$half.log"; exit 1; }
    done
done
python "$D/stage90/adni_width.py" read --charts "$O"/chart_*.json --scores "$O/score_b.json" > "$O/b.txt" 2>&1
cat "$O/b.txt"
echo "$(date '+%F %T') stage 90 B DONE"
