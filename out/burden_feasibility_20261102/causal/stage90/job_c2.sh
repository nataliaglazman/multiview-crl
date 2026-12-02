#!/bin/bash
# Stage 90 C's one repeat (C2) inside one Run:ai A100. Rules in HANDOFF section 6, written 30 Nov before any of C's
# results; rule 1 calls for the repeat because C's pick read 13 against k0 = 17. As job_c.sh, at k1 + 3 = 16 units:
# three seeds of stage 68's recipe with code batches, side by side, with the checkout's tracked warm.py. Then, with
# stage90/adni_width.py:
#   - each code exported, the gauge recomputed;
#   - charted at every width from 2 to s - 1 with B''s keep test (unseen subjects), its chart codes saved;
#   - the cross-seed score among the three;
#   - the readings against k1 = 13 (rule 1, the repeat) and the final code D (the pick at k + 1).
# Runs and logs go to adni/runs and adni/logs, as C's did. Everything else stays in adni/stage90/c2/, and only
# aggregate reports come back.
#   bash out/burden_feasibility_20261102/stage90/job_c2.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage90/c2
UNITS=16
K1=13
SEEDS="42 1 2"
P=adni_codebatch_predict1_c${UNITS}_20k
RECIPE=(--pool tail --t1key t1 --real --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units "$UNITS")
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs" "$A/runs" "$A/logs"
echo "$(date '+%F %T') stage 90 C2 on $(hostname): $P, seeds $SEEDS"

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
python "$D/stage90/adni_width.py" score "$O/score_c2.json" --codes "${codes[@]}" --agree-on unseen \
    > "$O/logs/score_c2.log" 2>&1
echo "$(date '+%F %T') scored"
wait
for seed in $SEEDS; do
    for half in even odd; do
        f="$O/chart_${P}_s${seed}_$half.json"
        [ -f "$f" ] || { echo "chart missing: $f"; tail -5 "$O/logs/chart_${P}_s${seed}_$half.log"; exit 1; }
    done
done
python "$D/stage90/adni_width.py" read --charts "$O"/chart_*.json --scores "$O/score_c2.json" --previous "$K1" --repeat \
    > "$O/c2.txt" 2>&1
python "$D/stage90/adni_width.py" final "$O/final_c2.json" --charts "$O"/chart_*.json --scores "$O/score_c2.json" \
    >> "$O/c2.txt" 2>&1 || echo "the final step (D) failed: see above" >> "$O/c2.txt"
cat "$O/c2.txt"
echo "$(date '+%F %T') stage 90 C2 DONE"
