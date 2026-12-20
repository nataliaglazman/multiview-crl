#!/bin/bash
# Stage 273 training (rules in causal/stage273/NOTES.md, written 19 Dec before any of its runs or code): one seed of
# arm H, stage 267 R's job (E512 on the scan alone) with one change: each view's network is C's backbone (the recipe's,
# one input channel), its 24^3 map averaged over 4 x 4 x 4 blocks to 6^3, then flatten and one linear map to 512 units,
# as E512 ends. Trains with this stage's trainer copy (stage273/warm.py), which equals stage 267's copy with --hybrid
# off (check_copy273.txt). Exports with this stage's export273.py and its warm.py (stage 228's export, with a loader
# that rebuilds the hybrid). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage273/job_train.sh SEED
# Stage 267's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage273
ARM=H
SEED=${1:?usage: job_train.sh SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
EVERY=2000
WARM_SHA=df8a8a58ebc4
EXPORT_SHA=acbec2fc5278
[ "$(sha256sum $D/stage273/warm.py | cut -c1-12)" = "$WARM_SHA" ] \
    || { echo "REFUSED: stage273/warm.py is not the checked copy $WARM_SHA"; exit 2; }
[ "$(sha256sum $D/stage273/export273.py | cut -c1-12)" = "$EXPORT_SHA" ] \
    || { echo "REFUSED: stage273/export273.py is not the checked $EXPORT_SHA"; exit 2; }
# Stage 267's COMMON (E512's flags without --residual); R added --cut-residual, H adds --hybrid (both: the scan alone).
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae)
EXTRA=(--hybrid)
MARK="^backbone: C's map per view \(the recipe's backbone, 465762 weights\) averaged over 4 x 4 x 4 blocks, flatten, one linear map 13824 -> 512; edge 96 code units 512$"
RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s$SEED
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$O/curves" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 267's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}"_step* "$A/logs/$RUN.log" "$O/exports/$RUN.npz" \
        "$O/exports_10k/${RUN}_step10k.npz" "$O/curves/${ARM}_s$SEED.json"; do
        if [ -e "$f" ]; then mv "$f" "$P/"; fi
    done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage273/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
echo "$(date '+%F %T') stage273/warm.py $A/bank_n4_96 cold 20000 $EVERY ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
PYTHONPATH=$D/stage273:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
    python "$D/stage273/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 "$EVERY" "${COMMON[@]}" "${EXTRA[@]}" \
    --seed "$SEED" >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
grep -qE "$MARK" "$A/logs/$RUN.log" || { echo "$RUN: no hybrid line with the expected network in its log (gate N)"; exit 1; }
export PYTHONPATH=$D/stage273:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python -c "import warm; assert warm.__file__.endswith('/stage273/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage273/export273.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
# Described: the step-10,000 checkpoint, exported from a folder holding the run's report and that checkpoint as model.pt.
f=$A/runs/${RUN}_step10k
mkdir -p "$f"
cp "$A/runs/$RUN/report.json" "$f/report.json"
cp "$A/runs/$RUN/model_10000.pt" "$f/model.pt"
python "$D/stage273/export273.py" "$O/exports_10k" "$f" >> "$O/logs/export_10k_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports_10k/${RUN}_step10k.npz" || { echo "missing export: $O/exports_10k/${RUN}_step10k.npz"; exit 1; }
# Described: the validation curve (aggregates), so that an early-stopping read can follow from the kept checkpoints.
python - "$A/runs/$RUN/report.json" "$O/curves/${ARM}_s$SEED.json" <<'EOF'
import json, sys
history = json.load(open(sys.argv[1]))["history"]
curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
          "train_top1": r["heldout"]["train_top1"]["mean"], "subjects": r["heldout"]["subjects"]} for r in history]
json.dump({"run": sys.argv[1].split("/")[-2], "curve": curve}, open(sys.argv[2], "w"), indent=1)
print("curve", len(curve), "evaluations, lowest held-out loss at step",
      min((r["heldout_loss"], r["step"]) for r in curve if r["step"] > 0)[1])
EOF
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
