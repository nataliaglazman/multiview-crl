#!/bin/bash
# Stage 274 training (rules in causal/stage274/NOTES.md, written 20 Dec before any of its runs or code): one arm and seed
# of stage 267's R (E512 on the scan alone) with one change, the readout after the fourth convolution:
#   G  an average over 2 x 2 x 2 cells to 64 x 3^3, then one linear map 1,728 -> 512;
#   S  one small network (64 -> 512, GELU, 512 -> 512) at every 6^3 cell, then the average over cells.
# Trains with this stage's trainer copy (stage274/warm.py), which equals stage 267's copy with --readout flat
# (check_copy274.txt). Exports with this stage's export274.py (stage 228's export, unchanged but for importing this
# copy, whose loader builds the readout). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage274/job_train.sh ARM SEED     (ARM G or S)
# Stage 267's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage274
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
EVERY=2000
case "$ARM" in
    G) EXTRA=(--cut-residual --readout grid3); TAG=scanonly_grid3; MARK='^readout: grid3, 885,248 weights' ;;
    S) EXTRA=(--cut-residual --readout shared); TAG=scanonly_shared; MARK='^readout: shared, 295,936 weights' ;;
    *) echo "REFUSED: unsupported arm: $ARM"; exit 2 ;;
esac
WARM_SHA=e881358e74d9
EXPORT_SHA=9be5c7821dcb
[ "$(sha256sum $D/stage274/warm.py | cut -c1-12)" = "$WARM_SHA" ] \
    || { echo "REFUSED: stage274/warm.py is not the checked copy $WARM_SHA"; exit 2; }
[ "$(sha256sum $D/stage274/export274.py | cut -c1-12)" = "$EXPORT_SHA" ] \
    || { echo "REFUSED: stage274/export274.py is not the checked $EXPORT_SHA"; exit 2; }
# E512's flags (stage 251's job_train.sh COMMON) without --residual, as stage 267's job has them.
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae)
RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_${TAG}_s$SEED
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 267's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}"_step* "$A/logs/$RUN.log" "$O/exports/$RUN.npz" \
        "$O/exports_10k/${RUN}_step10k.npz"; do
        if [ -e "$f" ]; then mv "$f" "$P/"; fi
    done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage274/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
echo "$(date '+%F %T') stage274/warm.py $A/bank_n4_96 cold 20000 $EVERY ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
PYTHONPATH=$D/stage274:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
    python "$D/stage274/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 "$EVERY" "${COMMON[@]}" "${EXTRA[@]}" \
    --seed "$SEED" >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
grep -qE "$MARK" "$A/logs/$RUN.log" || { echo "$RUN: no line for arm $ARM ($MARK) in its log"; exit 1; }
export PYTHONPATH=$D/stage274:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python -c "import warm; assert warm.__file__.endswith('/stage274/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage274/export274.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
# The step-10,000 checkpoint, exported from a folder holding the run's report and that checkpoint as model.pt.
f=$A/runs/${RUN}_step10k
mkdir -p "$f"
cp "$A/runs/$RUN/report.json" "$f/report.json"
cp "$A/runs/$RUN/model_10000.pt" "$f/model.pt"
python "$D/stage274/export274.py" "$O/exports_10k" "$f" >> "$O/logs/export_ckpt_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports_10k/${RUN}_step10k.npz" || { echo "missing export: $O/exports_10k/${RUN}_step10k.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
