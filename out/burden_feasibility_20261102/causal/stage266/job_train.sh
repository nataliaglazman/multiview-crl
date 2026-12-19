#!/bin/bash
# Stage 266 training (rules in causal/stage266/NOTES.md, written 18 Dec before any of its runs or code): one arm and seed
# of E512 (stage 251: the recipe's InfoNCE on the autoencoder's encoder, 512 units, C's pipeline) retrained with stronger
# augmentation, each view of each person its own draw: moderate (M) or strong (S). Trains with this stage's trainer copy
# (stage266/warm.py, with augment266.py), which equals stage 228's copy with the augmentation off (check_copy266.txt).
# Exports step 20,000 and step 10,000 with stage 228's export228.py and its warm.py, unchanged (the architecture is
# stage 228's; the export reads clean scans). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage266/job_train.sh ARM SEED     (ARM M or S)
# Stage 251's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage266
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
case "$ARM" in
    M) EXTRA=(--jitter 5 --rotate 8 --aug-gamma 0.3 --aug-bias 0.1 --aug-noise 0.05); TAG=augmod ;;
    S) EXTRA=(--jitter 8 --rotate 15 --aug-gamma 0.5 --aug-bias 0.2 --aug-blur 1 --aug-noise 0.1); TAG=augstr ;;
    *) echo "REFUSED: unsupported arm: $ARM"; exit 2 ;;
esac
WARM_SHA=b5692ff4cf3c
AUG_SHA=59a3c048bfe7
[ "$(sha256sum $D/stage266/warm.py | cut -c1-12)" = "$WARM_SHA" ] \
    || { echo "REFUSED: stage266/warm.py is not the checked copy $WARM_SHA"; exit 2; }
[ "$(sha256sum $D/stage266/augment266.py | cut -c1-12)" = "$AUG_SHA" ] \
    || { echo "REFUSED: stage266/augment266.py is not the checked $AUG_SHA"; exit 2; }
[ "$(sha256sum $D/stage228/warm.py | cut -c1-12)" = 9a37181e57fe ] \
    || { echo "REFUSED: stage228/warm.py is not stage 228's copy 9a37181e57fe"; exit 2; }
[ "$(sha256sum $D/stage228/export228.py | cut -c1-12)" = e39d2e2c8bc3 ] \
    || { echo "REFUSED: stage228/export228.py is not e39d2e2c8bc3"; exit 2; }
# E512's flags (stage 251's job_train.sh COMMON) without its moves; each arm sets its own moves and intensity changes.
COMMON=(--pool tail --t1key t1 --real --residual --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae)
RUN=adni_n4_96_codebatch_predict0_c512_20k_aeenc_${TAG}_s$SEED
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 251's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}_step10k" "$A/logs/$RUN.log" "$O/exports/$RUN.npz" \
        "$O/exports_10k/${RUN}_step10k.npz"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage266/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
echo "$(date '+%F %T') stage266/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
PYTHONPATH=$D/stage266:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
    python "$D/stage266/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" \
    --seed "$SEED" >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
grep -qE '^residual recomputed from each augmented scan: .* PASSES$' "$A/logs/$RUN.log" \
    || { echo "$RUN: no passing residual check in its log"; exit 1; }
export PYTHONPATH=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python -c "import warm; assert warm.__file__.endswith('/stage228/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage228/export228.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
# Described: the step-10,000 checkpoint, exported the same way from a folder holding its report and that checkpoint.
K=$A/runs/${RUN}_step10k
mkdir -p "$K"
cp "$A/runs/$RUN/report.json" "$K/report.json"
cp "$A/runs/$RUN/model_10000.pt" "$K/model.pt"
python "$D/stage228/export228.py" "$O/exports_10k" "$K" > "$O/logs/export10k_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports_10k/${RUN}_step10k.npz" || { echo "missing export: $O/exports_10k/${RUN}_step10k.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
