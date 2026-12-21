#!/bin/bash
# Stage 288 training (rules in causal/stage288/NOTES.md, written 21 Dec before any of its runs or code): one width and
# seed of the contrastive ladder C_w, stage 267's arm R (E512 on the scan alone, from E512's untrained start with the
# residual channel's weights cut) with one change, --content-units WIDTH in place of 512. Trains with stage 267's
# trainer copy (stage267/warm.py, unchanged), then exports all ten checkpoints (2,000 to 20,000 steps) with stage 228's
# export228.py, each from a folder holding the run's report and a link to that checkpoint as model.pt (stage 272's way),
# checks each export records its step, and writes the validation curve (aggregates) for the stopping rule. Run inside
# Run:ai:
#   bash out/burden_feasibility_20261102/stage288/job_train.sh WIDTH SEED     (WIDTH 256, 128, 64, 32, 16 or 8)
# Stage 267's job_train.sh (arm R) and stage 272's job_s272.sh (the checkpoint exports), adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage288
WIDTH=${1:?usage: job_train.sh WIDTH SEED}
SEED=${2:?usage: job_train.sh WIDTH SEED}
case " 256 128 64 32 16 8 " in *" $WIDTH "*) ;; *) echo "REFUSED: unsupported width: $WIDTH"; exit 2 ;; esac
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
EVERY=2000
WARM_SHA=cee2a4d38d02
[ "$(sha256sum $D/stage267/warm.py | cut -c1-12)" = "$WARM_SHA" ] \
    || { echo "REFUSED: stage267/warm.py is not stage 267's copy $WARM_SHA"; exit 2; }
[ "$(sha256sum $D/stage267/vicreg267.py | cut -c1-12)" = db2cf518f12b ] \
    || { echo "REFUSED: stage267/vicreg267.py is not db2cf518f12b"; exit 2; }
[ "$(sha256sum $D/stage228/warm.py | cut -c1-12)" = 9a37181e57fe ] \
    || { echo "REFUSED: stage228/warm.py is not stage 228's copy 9a37181e57fe"; exit 2; }
[ "$(sha256sum $D/stage228/export228.py | cut -c1-12)" = e39d2e2c8bc3 ] \
    || { echo "REFUSED: stage228/export228.py is not e39d2e2c8bc3"; exit 2; }
# Stage 267's arm R: its COMMON with --content-units WIDTH, and EXTRA --cut-residual.
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units "$WIDTH" --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae)
EXTRA=(--cut-residual)
MARK='^input: the scan alone'
RUN=adni_n4_96_codebatch_predict0_c${WIDTH}_20k_j3_aeenc_scanonly_s$SEED
TAG=c${WIDTH}_s$SEED
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/ckpt" "$O/exports_ckpt" "$O/curves" "$A/runs" "$A/logs"
if [ -e "$O/DONE_$TAG" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 267's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$A/logs/$RUN.log" ] || compgen -G "$O/exports_ckpt/${RUN}_step*" > /dev/null; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/logs/$RUN.log" "$O/ckpt/${RUN}"_step* "$O/exports_ckpt/${RUN}"_step*.npz \
        "$O/curves/$TAG.json"; do
        if [ -e "$f" ] || [ -L "$f" ]; then mv "$f" "$P/"; fi
    done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') width $WIDTH seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage267/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
echo "$(date '+%F %T') stage267/warm.py $A/bank_n4_96 cold 20000 $EVERY ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
PYTHONPATH=$D/stage267:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
    python "$D/stage267/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 "$EVERY" "${COMMON[@]}" "${EXTRA[@]}" \
    --seed "$SEED" >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
grep -qE "$MARK" "$A/logs/$RUN.log" || { echo "$RUN: no scan-only line ($MARK) in its log"; exit 1; }
python - "$A/runs/$RUN/report.json" "$WIDTH" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))["args"]
assert a["content_units"] == sys.argv[2] and a["cut_residual"] == "True" and a["backbone"] == "ae", a
print("report: content units", a["content_units"], "cut residual", a["cut_residual"], "backbone", a["backbone"])
EOF
# The validation curve (aggregates): every evaluation's held-out loss on the 275 validation people (stage 272's script).
python - "$A/runs/$RUN/report.json" "$O/curves/$TAG.json" <<'EOF'
import json, sys
history = json.load(open(sys.argv[1]))["history"]
curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
          "train_top1": r["heldout"]["train_top1"]["mean"], "subjects": r["heldout"]["subjects"],
          "effective_rank": r["heldout"]["effective_rank"]} for r in history]
json.dump({"run": sys.argv[1].split("/")[-2], "curve": curve}, open(sys.argv[2], "w"), indent=1)
print("curve", sys.argv[1].split("/")[-2], len(curve), "evaluations, lowest held-out loss at step",
      min((r["heldout_loss"], r["step"]) for r in curve if r["step"] > 0)[1])
EOF
# An export is good if it loads and records the expected step (stage 272's check).
good_export() { # FILE STEP
    [ -f "$1" ] && [ "$(PYTHONPATH= python -c "import json, sys, numpy as np
print(json.loads(str(np.load(sys.argv[1])['meta']))['step'])" "$1" 2> /dev/null)" = "$2" ]
}
EXPORT_PATH=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:.
PYTHONPATH=$EXPORT_PATH python -c "import warm; assert warm.__file__.endswith('/stage228/warm.py'), warm.__file__
print('export imports', warm.__file__, 'device', warm.pick_device())"
for step in $(seq 2000 2000 20000); do
    k=$(( step / 1000 ))
    ckpt=$PWD/$A/runs/$RUN/model_$(printf %05d "$step").pt
    test -f "$ckpt" || { echo "missing checkpoint: $ckpt"; exit 1; }
    f=$O/ckpt/${RUN}_step${k}k
    out=$O/exports_ckpt/${RUN}_step${k}k.npz
    mkdir -p "$f"
    cp "$A/runs/$RUN/report.json" "$f/report.json"
    ln -sfn "$ckpt" "$f/model.pt"
    if [ -e "$out" ] && ! good_export "$out" "$step"; then rm -f "$out"; fi
    PYTHONPATH=$EXPORT_PATH python "$D/stage228/export228.py" "$O/exports_ckpt" "$f" >> "$O/logs/export_$TAG.log" 2>&1
    good_export "$out" "$step" || { echo "missing export: $out (or it records another step than $step)"; exit 1; }
done
echo "$(date '+%F %T') exported ten checkpoints of $RUN"
echo DONE > "$O/DONE_$TAG"
echo "$(date '+%F %T') width $WIDTH seed $SEED DONE"
