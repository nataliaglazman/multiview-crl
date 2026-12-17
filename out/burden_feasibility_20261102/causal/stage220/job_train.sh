#!/bin/bash
# Stage 220 training (rules in causal/stage220/NOTES.md, written 15 Dec before any of its runs): one arm and seed of
# stage 131's 2 mm 20-unit recipe, then its export. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage220/job_train.sh ARM SEED     (ARM X: --recon-target other; CV: no change)
# Trains with stage220/warm.py (submit_s220.sh checks it) and keeps a checkpoint every 2,000 steps. The export is
# stage220/export220.py: stage90/adni_width.py's export with the copy imported as warm. Stage 205's job_train.sh
# (f92a571b4cba), adapted: a preempted run's partial folder is moved aside and the run trains again from step 0.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
case "$ARM" in
    X) EXTRA=(--recon-weight auto --recon-target other); TAG=xrecon ;;
    CV) EXTRA=(); TAG=v100 ;;
    *) echo "unsupported arm: $ARM"; exit 2 ;;
esac
O=$A/stage220
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints)
RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_${TAG}_s$SEED
export PYTHONPATH=$D/stage220:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted).
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/logs/$RUN.log" "$O/exports/$RUN.npz"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage220/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') stage220/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]:-} --seed $SEED" \
    > "$A/logs/$RUN.log"
python "$D/stage220/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage220/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage220/export220.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
