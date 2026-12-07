#!/bin/bash
# Stage 150: train one 2 mm ADNI code at one width and seed, export it, and score it with stage 109's TwoNN code.
# Run inside Run:ai: bash out/burden_feasibility_20261102/stage150/job_s150.sh UNITS SEED
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
UNITS=${1:?usage: job_s150.sh UNITS SEED}
SEED=${2:?usage: job_s150.sh UNITS SEED}
case " 16 32 64 128 512 1024 " in *" $UNITS "*) ;; *) echo "unsupported width: $UNITS"; exit 2 ;; esac
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
O=$A/stage150/c$UNITS
RUN=adni_n4_96_codebatch_predict1_c${UNITS}_20k_j3_s${SEED}
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ] || [ -e "$O/twonn_s$SEED.json" ]; then
    echo "stage 150 outputs already exist for c$UNITS seed $SEED; refusing to overwrite"
    exit 1
fi
failed_marker="$O/FAILED_s$SEED"
finish() {
    status=$?
    trap - EXIT
    if [ "$status" -ne 0 ]; then
        printf 'exit=%s\n' "$status" > "$failed_marker"
    fi
    exit "$status"
}
trap finish EXIT

RECIPE=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0
    --contrastive-loss-type infonce --predict-weight 1 --code-batches 500 --code-neighbours 31
    --content-units "$UNITS")
threads 8
echo "$(date '+%F %T') stage 150 c$UNITS seed $SEED on $(hostname): $RUN"
echo "$(date '+%F %T') warm.py $A/bank_n4_96 cold 20000 2000 ${RECIPE[*]} --seed $SEED" > "$A/logs/$RUN.log"
python "$D/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${RECIPE[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }

threads 8
python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$RUN" \
    > "$O/logs/export_s$SEED.log" 2>&1
export_path="$O/exports/$RUN.npz"
test -f "$export_path" || { echo "missing export: $export_path"; exit 1; }

threads 1
python "$D/stage109/adni_twonn.py" score "$O/twonn_s$SEED.json" \
    --manifest "$A/bank_n4_64/manifest.csv" --anchors "$A/stage105/anchors.csv" \
    --codes "2mm_c${UNITS}_s${SEED}=$export_path" > "$O/logs/twonn_s$SEED.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/twonn_s$SEED.json"; then
    echo "TwoNN aggregate unexpectedly contains a subject ID"
    exit 1
fi
echo DONE > "$O/DONE_s$SEED"
echo "$(date '+%F %T') stage 150 c$UNITS seed $SEED DONE"
