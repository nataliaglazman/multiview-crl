#!/bin/bash
# Stage 187 training (rules in causal/stage187/NOTES.md, written 11 Dec about 13:15, before any of its results): one arm
# and seed of stage 150's 2 mm recipe, then its export. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage187/job_s187.sh noaug64|long512 SEED
# noaug64: 64 units, --jitter 0 --rotate 0, 20,000 steps from cold. long512: stage 150's 512-unit run continued for
# 20,000 more steps from its final model (--init-run), --jitter 3 --rotate 3. The cluster's warm.py and
# stage90/adni_width.py, unchanged since stage 150.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
ARM=${1:?usage: job_s187.sh noaug64|long512 SEED}
SEED=${2:?usage: job_s187.sh noaug64|long512 SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
COMMON=(--pool tail --t1key t1 --real --residual --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1
    --code-batches 500 --code-neighbours 31)
case "$ARM" in
    noaug64) RUN=adni_n4_96_codebatch_predict1_c64_20k_j0_s$SEED
             EXTRA=(--jitter 0 --rotate 0 --content-units 64) ;;
    long512) RUN=adni_n4_96_codebatch_predict1_c512_40k_j3_s$SEED
             START=$A/runs/adni_n4_96_codebatch_predict1_c512_20k_j3_s$SEED/model.pt
             test -f "$START" || { echo "missing $START"; exit 1; }
             EXTRA=(--jitter 3 --rotate 3 --content-units 512 --init-run "$START") ;;
    *) echo "unsupported arm: $ARM"; exit 2 ;;
esac
O=$A/stage187/$ARM
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then echo "$RUN already exists; refusing to overwrite"; exit 1; fi
echo "$(date '+%F %T') stage 187 $ARM seed $SEED on $(hostname): $RUN; warm.py $(sha256sum $D/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" > "$A/logs/$RUN.log"
python "$D/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
grep -E '^step 20000 ' "$A/logs/$RUN.log" | cut -c1-160 > "$O/logs/final_s$SEED.txt" || true
python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$RUN" > "$O/logs/export_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
echo DONE > "$O/DONE_s$SEED"
echo "$(date '+%F %T') stage 187 $ARM seed $SEED DONE"
