#!/bin/bash
# Stage 90 C3 inside one Run:ai A100: one pass at 32 units. Rules (rule E) in HANDOFF section 6, written 1 Dec before
# it was submitted; it changes none of stage 90's verdicts. As job_c2.sh, at 32 units: three seeds of stage 68's recipe
# with code batches, side by side, with the checkout's tracked warm.py. Then, with stage90/adni_width.py:
#   - each code exported, the gauge recomputed;
#   - charted at every width from 2 to 31 with B''s keep test (unseen subjects), its chart codes saved;
#   - the cross-seed score among the three;
#   - the readings (no --previous: rule 1 is decided) and D (the pick at k + 1), described only.
# Runs and logs go to adni/runs and adni/logs, as C's did. Everything else stays in adni/stage90/c3/, and only
# aggregate reports come back.
#   bash out/burden_feasibility_20261102/stage90/job_c3.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage90/c3
UNITS=32
SEEDS="42 1 2"
P=adni_codebatch_predict1_c${UNITS}_20k
RECIPE=(--pool tail --t1key t1 --real --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units "$UNITS")
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs" "$A/runs" "$A/logs"
echo "$(date '+%F %T') stage 90 C3 on $(hostname): $P, seeds $SEEDS"

threads 5
for seed in $SEEDS; do
    name=${P}_s$seed
    if grep -qE '^(TEST|DONE)' "$A/logs/$name.log" 2> /dev/null; then echo "$name is already done"; continue; fi
    rm -rf "${A:?}/runs/$name"
    echo "$(date '+%F %T') $name: warm.py $A/bank_n4_64 cold 20000 2000 ${RECIPE[*]} --seed $seed" > "$A/logs/$name.log"
    python "$D/warm.py" "$A/bank_n4_64" "$A/runs/$name" cold 20000 2000 "${RECIPE[@]}" --seed "$seed" \
        >> "$A/logs/$name.log" 2>&1 &
done
wait
paths=()
codes=()
for seed in $SEEDS; do
    name=${P}_s$seed
    grep -qE '^(TEST|DONE)' "$A/logs/$name.log" || { echo "$name did not finish: $(tail -2 "$A/logs/$name.log")"; exit 1; }
    paths+=("$A/runs/$name")
    codes+=("$name=$O/exports/$name.npz")
done
echo "$(date '+%F %T') trained"

threads 8
python "$D/stage90/adni_width.py" export "$O/exports" "${paths[@]}"
echo "$(date '+%F %T') exported"
threads 3
for seed in $SEEDS; do
    name=${P}_s$seed
    for first in 2 3; do
        half=$([ "$first" = 2 ] && echo even || echo odd)
        widths=$(seq "$first" 2 $((UNITS - 1)))
        # shellcheck disable=SC2086
        python "$D/stage90/adni_width.py" chart "$O/chart_${name}_$half.json" "$O/exports/$name.npz" --agree-on unseen \
            --units $widths --save-units $widths > "$O/logs/chart_${name}_$half.log" 2>&1 &
    done
done
python "$D/stage90/adni_width.py" score "$O/score_c3.json" --codes "${codes[@]}" --agree-on unseen \
    > "$O/logs/score_c3.log" 2>&1
echo "$(date '+%F %T') scored"
wait
for seed in $SEEDS; do
    for half in even odd; do
        f="$O/chart_${P}_s${seed}_$half.json"
        [ -f "$f" ] || { echo "chart missing: $f"; tail -5 "$O/logs/chart_${P}_s${seed}_$half.log"; exit 1; }
    done
done
echo "$(date '+%F %T') charted"
python "$D/stage90/adni_width.py" read --charts "$O"/chart_*.json --scores "$O/score_c3.json" > "$O/c3.txt" 2>&1
python "$D/stage90/adni_width.py" final "$O/final_c3.json" --charts "$O"/chart_*.json --scores "$O/score_c3.json" \
    >> "$O/c3.txt" 2>&1 || echo "the final step (D) failed: see above" >> "$O/c3.txt"
cat "$O/c3.txt"
echo "$(date '+%F %T') stage 90 C3 DONE"
