#!/bin/bash
# Stage 201 training (rules in causal/stage201/NOTES.md, written 13 Dec about 20:33, before any of its runs): one arm and
# seed of stage 131's 2 mm 20-unit recipe with one change, then its export. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage201/job_s201.sh imix|linhead SEED
# imix: --imix (i-Mix on the global InfoNCE). linhead: --linear-head (TailCode's head one linear map). Both train with
# this stage's copy of warm.py (stage201/warm.py: the cluster's 69506dc92387 with the two flags; submit_s201.sh checks
# it) and keep a checkpoint every 2,000 steps. The export runs stage90/adni_width.py (04369a9e05ec) with the copy first
# on the path, so it is imported as warm and a linear head loads.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
ARM=${1:?usage: job_s201.sh imix|linhead SEED}
SEED=${2:?usage: job_s201.sh imix|linhead SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints)
case "$ARM" in
    imix) RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_imix_s$SEED
          EXTRA=(--imix) ;;
    linhead) RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_linhead_s$SEED
             EXTRA=(--linear-head) ;;
    *) echo "unsupported arm: $ARM"; exit 2 ;;
esac
O=$A/stage201
export PYTHONPATH=$D/stage201:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then echo "$RUN already exists; refusing to overwrite"; exit 1; fi
echo "$(date '+%F %T') stage 201 $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage201/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') stage201/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" > "$A/logs/$RUN.log"
python "$D/stage201/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage201/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') stage 201 $ARM seed $SEED DONE"
