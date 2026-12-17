#!/bin/bash
# Stage 222 training (rules in causal/stage222/NOTES.md, written 15 Dec before any of its runs): one arm and seed of
# stage 131's 2 mm 20-unit recipe with its loss (A) or its network (E) swapped, then its export, and the export of its
# step-10,000 checkpoint (described). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage222/job_train.sh ARM SEED     (ARM A or E)
# Trains with stage222/warm.py (submit_s222.sh checks it) and keeps a checkpoint every 2,000 steps. The export is
# stage222/export222.py: stage90/adni_width.py's export with the copy imported as warm, and for E the autoencoder's
# encoders rebuilt. Stage 205's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage222
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
case "$ARM" in
    A) EXTRA=(--recon-only); TAG=recononly ;;
    E) EXTRA=(--backbone ae); TAG=aeenc ;;
    *) echo "unsupported arm: $ARM"; exit 2 ;;
esac
# Stage 131's recipe with --predict-weight 0 (both arms drop the prediction term; NOTES.md).
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints)
RUN=adni_n4_96_codebatch_predict0_c20_20k_j3_${TAG}_s$SEED
export PYTHONPATH=$D/stage222:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 205's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}_step10k" "$A/logs/$RUN.log" "$O/exports/$RUN.npz" \
        "$O/exports_10k/${RUN}_step10k.npz"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage222/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') stage222/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
python "$D/stage222/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage222/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage222/export222.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
# Described: the step-10,000 checkpoint, exported the same way from a folder holding its report and that checkpoint.
K=$A/runs/${RUN}_step10k
mkdir -p "$K"
cp "$A/runs/$RUN/report.json" "$K/report.json"
cp "$A/runs/$RUN/model_10000.pt" "$K/model.pt"
python "$D/stage222/export222.py" "$O/exports_10k" "$K" > "$O/logs/export10k_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports_10k/${RUN}_step10k.npz" || { echo "missing export: $O/exports_10k/${RUN}_step10k.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
