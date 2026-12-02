#!/bin/bash
# Stage 90 B' inside one Run:ai A100 (rule change recorded in HANDOFF section 6, 30 Nov about 11:45, before any of its
# results): B's two exports re-read with chart_check's step 1 keeping a direction only if it agrees across views on the
# 431 subjects the encoder never saw (adni_width.py --agree-on unseen). No training. Copied to
# out/burden_feasibility_20261102/stage90/ on the cluster beside B's files; outputs stay in adni/stage90/b2/, and only
# its aggregate reports (chart and score JSONs, b2.txt, logs) are copied back.
#   bash out/burden_feasibility_20261102/stage90/job_b2.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
E=$A/stage90/exports
O=$A/stage90/b2
RUNS="adni_predict1_c24_20k adni_predict1_c24_20k_s1"
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 THREADS=3
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 90 B2 on $(hostname)"
codes=()
for run in $RUNS; do
    [ -f "$E/$run.npz" ] || { echo "no export of $run"; exit 1; }
    codes+=("$run=$E/$run.npz")
    for first in 2 3; do
        half=$([ "$first" = 2 ] && echo even || echo odd)
        # shellcheck disable=SC2046
        python "$D/stage90/adni_width.py" chart "$O/chart_${run}_$half.json" "$E/$run.npz" --agree-on unseen \
            --units $(seq "$first" 2 23) > "$O/logs/chart_${run}_$half.log" 2>&1 &
    done
done
python "$D/stage90/adni_width.py" score "$O/score_b2.json" --codes "${codes[@]}" --agree-on unseen \
    > "$O/logs/score_b2.log" 2>&1
echo "$(date '+%F %T') scored"
wait
for run in $RUNS; do
    for half in even odd; do
        [ -f "$O/chart_${run}_$half.json" ] || { echo "chart $run $half failed:"; tail -5 "$O/logs/chart_${run}_$half.log"; exit 1; }
    done
done
python "$D/stage90/adni_width.py" read --charts "$O"/chart_*.json --scores "$O/score_b2.json" > "$O/b2.txt" 2>&1
cat "$O/b2.txt"
echo "$(date '+%F %T') stage 90 B2 DONE"
