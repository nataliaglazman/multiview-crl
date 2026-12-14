#!/bin/bash
# Stage 189 training (rules in causal/stage189/NOTES.md, written 11 Dec about 18:35, before any of its runs): one arm and
# seed of stage 131's 2 mm 20-unit recipe, then its export. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage189/job_s189.sh uniform|replica SEED
# uniform: --uniform in place of --code-batches 500 --code-neighbours 31 (seeds 42, 1, 2). replica: stage 131's recipe
# again (seed 42 only). Both keep a checkpoint every 2,000 steps. The cluster's warm.py and stage90/adni_width.py are
# stage 131's (submit_s189.sh checks their hashes).
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
ARM=${1:?usage: job_s189.sh uniform|replica SEED}
SEED=${2:?usage: job_s189.sh uniform|replica SEED}
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --keep-checkpoints)
case "$ARM" in
    uniform) case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
             RUN=adni_n4_96_uniform_predict1_c20_20k_j3_s$SEED
             EXTRA=(--uniform) ;;
    replica) [ "$SEED" = 42 ] || { echo "the replica is seed 42 only"; exit 2; }
             RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s$SEED
             EXTRA=(--code-batches 500 --code-neighbours 31) ;;
    *) echo "unsupported arm: $ARM"; exit 2 ;;
esac
O=$A/stage189
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then echo "$RUN already exists; refusing to overwrite"; exit 1; fi
echo "$(date '+%F %T') stage 189 $ARM seed $SEED on $(hostname): $RUN; warm.py $(sha256sum $D/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" > "$A/logs/$RUN.log"
python "$D/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') stage 189 $ARM seed $SEED DONE"
