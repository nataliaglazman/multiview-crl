#!/bin/bash
# Stage 267 training (rules in causal/stage267/NOTES.md, written 19 Dec before any of its runs or code): one arm and seed
# of E512 (stage 251: the recipe's InfoNCE on the autoencoder's encoder, 512 units, C's pipeline) with one change:
#   V  VICReg in place of the InfoNCE (the InfoNCE logged without gradient);
#   K  an evaluation and a kept checkpoint every 1,000 steps (E512: 2,000), every checkpoint exported, and the
#      validation curve written for the stopping rule;
#   W  one encoder shared by both views;
#   R  the scan alone, from E512's untrained start with the residual channel's weights cut.
# Trains with this stage's trainer copy (stage267/warm.py, with vicreg267.py), which equals stage 228's copy with its
# three flags off (check_copy267.txt). Exports with stage 228's export228.py and its warm.py, unchanged (the architecture
# is stage 228's; the export reads clean scans). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage267/job_train.sh ARM SEED     (ARM V, K, W or R)
# Stage 266's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage267
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
EVERY=2000
case "$ARM" in
    V) EXTRA=(--residual --vicreg); TAG=vicreg; MARK='^objective: VICReg' ;;
    K) EXTRA=(--residual); TAG=ckpt1k; EVERY=1000; MARK='^step +1000 val top-1' ;;
    W) EXTRA=(--residual --shared-encoder); TAG=shared; MARK='^one encoder shared by both views$' ;;
    R) EXTRA=(--cut-residual); TAG=scanonly; MARK='^input: the scan alone' ;;
    *) echo "REFUSED: unsupported arm: $ARM"; exit 2 ;;
esac
WARM_SHA=cee2a4d38d02
VIC_SHA=db2cf518f12b
[ "$(sha256sum $D/stage267/warm.py | cut -c1-12)" = "$WARM_SHA" ] \
    || { echo "REFUSED: stage267/warm.py is not the checked copy $WARM_SHA"; exit 2; }
[ "$(sha256sum $D/stage267/vicreg267.py | cut -c1-12)" = "$VIC_SHA" ] \
    || { echo "REFUSED: stage267/vicreg267.py is not the checked $VIC_SHA"; exit 2; }
[ "$(sha256sum $D/stage228/warm.py | cut -c1-12)" = 9a37181e57fe ] \
    || { echo "REFUSED: stage228/warm.py is not stage 228's copy 9a37181e57fe"; exit 2; }
[ "$(sha256sum $D/stage228/export228.py | cut -c1-12)" = e39d2e2c8bc3 ] \
    || { echo "REFUSED: stage228/export228.py is not e39d2e2c8bc3"; exit 2; }
# E512's flags (stage 251's job_train.sh COMMON) without --residual, which every arm but R adds back.
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae)
RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_${TAG}_s$SEED
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$O/exports_ckpt" "$O/curves" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 266's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}"_step* "$A/logs/$RUN.log" "$O/exports/$RUN.npz" \
        "$O/exports_10k/${RUN}_step10k.npz" "$O/exports_ckpt/${RUN}"_step*.npz "$O/curves/${ARM}_s$SEED.json"; do
        if [ -e "$f" ]; then mv "$f" "$P/"; fi
    done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage267/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
echo "$(date '+%F %T') stage267/warm.py $A/bank_n4_96 cold 20000 $EVERY ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
PYTHONPATH=$D/stage267:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
    python "$D/stage267/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 "$EVERY" "${COMMON[@]}" "${EXTRA[@]}" \
    --seed "$SEED" >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
grep -qE "$MARK" "$A/logs/$RUN.log" || { echo "$RUN: no line for arm $ARM ($MARK) in its log"; exit 1; }
export PYTHONPATH=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python -c "import warm; assert warm.__file__.endswith('/stage228/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage228/export228.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
# A checkpoint is exported the same way from a folder holding the run's report and that checkpoint as model.pt.
checkpoint() { # STEP DEST
    local k=$(( $1 / 1000 )) f
    f=$A/runs/${RUN}_step${k}k
    mkdir -p "$f"
    cp "$A/runs/$RUN/report.json" "$f/report.json"
    cp "$A/runs/$RUN/model_$(printf %05d "$1").pt" "$f/model.pt"
    python "$D/stage228/export228.py" "$2" "$f" >> "$O/logs/export_ckpt_${ARM}_s$SEED.log" 2>&1
    test -f "$2/${RUN}_step${k}k.npz" || { echo "missing export: $2/${RUN}_step${k}k.npz"; exit 1; }
}
if [ "$ARM" = K ]; then
    # Every checkpoint, 1,000 to 20,000, for the trajectory and the stopping rule; the validation curve (aggregates).
    for step in $(seq 1000 1000 20000); do checkpoint "$step" "$O/exports_ckpt"; done
    python - "$A/runs/$RUN/report.json" "$O/curves/${ARM}_s$SEED.json" <<'EOF'
import json, sys
history = json.load(open(sys.argv[1]))["history"]
curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
          "train_top1": r["heldout"]["train_top1"]["mean"], "subjects": r["heldout"]["subjects"]} for r in history]
json.dump({"run": sys.argv[1].split("/")[-2], "curve": curve}, open(sys.argv[2], "w"), indent=1)
print("curve", len(curve), "evaluations, lowest held-out loss at step",
      min((r["heldout_loss"], r["step"]) for r in curve if r["step"] > 0)[1])
EOF
else
    # Described: the step-10,000 checkpoint.
    checkpoint 10000 "$O/exports_10k"
fi
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
