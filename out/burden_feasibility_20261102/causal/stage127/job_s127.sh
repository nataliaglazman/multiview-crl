#!/bin/bash
# Stage 127 inside one Run:ai A100 (rule Y in HANDOFF section 6, written 4 Dec about 15:20, before it was submitted):
# stage 114's job one width up, with only its names and width changed. Stage 90's recipe (C3's flags) at UNITS = 512,
# three seeds side by side, with the
# checkout's tracked warm.py. Then each code exported with stage90/adni_width.py, as stage 90 did, and TwoNN scored
# with stage 107's adni_purepy.py (imported unchanged) through the cluster's stage109/adni_twonn.py, unchanged. Runs and
# logs go to adni/runs and adni/logs; the exports stay in adni/stage127/cUNITS/. Only aggregate reports come back. The
# width counts with at least 2 of its 3 codes.
#   UNITS=512 bash out/burden_feasibility_20261102/stage127/job_s127.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
UNITS=${UNITS:-512}
O=$A/stage127/c$UNITS
SEEDS="42 1 2"
P=adni_codebatch_predict1_c${UNITS}_20k
RECIPE=(--pool tail --t1key t1 --real --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units "$UNITS")
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs" "$A/runs" "$A/logs"
echo "$(date '+%F %T') stage 127 c$UNITS on $(hostname): $P, seeds $SEEDS"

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
    if grep -qE '^(TEST|DONE)' "$A/logs/$name.log"; then
        paths+=("$A/runs/$name")
        codes+=("c${UNITS}_s$seed=$O/exports/$name.npz")
    else
        echo "$name did not finish: $(tail -2 "$A/logs/$name.log")"
    fi
done
[ "${#paths[@]}" -ge 2 ] || { echo "stage 127 c$UNITS: fewer than 2 of 3 runs finished"; exit 1; }
echo "$(date '+%F %T') trained (${#paths[@]} of 3)"

threads 8
python "$D/stage90/adni_width.py" export "$O/exports" "${paths[@]}"
echo "$(date '+%F %T') exported"
threads 1
python "$D/stage109/adni_twonn.py" score "$O/twonn_c$UNITS.json" --manifest "$A/bank_n4_64/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --codes "${codes[@]}" > "$O/logs/twonn.log" 2>&1
cat "$O/logs/twonn.log"
echo "$(date '+%F %T') stage 127 c$UNITS DONE"
