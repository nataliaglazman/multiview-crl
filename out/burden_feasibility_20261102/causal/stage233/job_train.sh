#!/bin/bash
# Stage 233 training (rules in causal/stage233/NOTES.md, written 16 Dec before any of its runs): one seed of H, stage
# 131's 2 mm 20-unit recipe exactly as stage 220's CV ran it, trained on the fixed half of the training subjects in
# adni/stage233/half_rows.npy (--train-rows), then its export, the export of its step-10,000 checkpoint, and the export
# of CV's step-10,000 checkpoint of the same seed. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage233/job_train.sh SEED
# Trains with stage233/warm.py (submit_s233.sh checks it) and keeps a checkpoint every 2,000 steps. H's exports are
# stage233/export233.py (stage90/adni_width.py's export with the copy as warm, the gauge over the listed rows); CV's is
# stage 220's export220.py, unchanged, with stage 220's copy as warm. Stage 220's and 228's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage233
SEED=${1:?usage: job_train.sh SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
HALF=$O/half_rows.npy
HALF_SHA=8ff525932d5d38727095101c18509e016bb883224bf24cd68fbb45cdc079eec3
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints)
RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_half_s$SEED
CV=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$SEED
P233=$D/stage233:$D/stage90:$D:out/regional_pilot_20261028/shim:.
P220=$D/stage220:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONPATH=$P233
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$O/cv_runs_10k" "$O/cv_exports_10k" "$A/runs" "$A/logs"
if [ -e "$O/DONE_H_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
[ "$(sha256sum "$HALF" | cut -c1-64)" = "$HALF_SHA" ] || { echo "$HALF is not the drawn half"; exit 1; }
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 220's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ] || [ -e "$O/cv_runs_10k/${CV}_step10k" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}_step10k" "$A/logs/$RUN.log" "$O/exports/$RUN.npz" \
        "$O/exports_10k/${RUN}_step10k.npz" "$O/cv_runs_10k/${CV}_step10k" "$O/cv_exports_10k/${CV}_step10k.npz"; do
        [ -e "$f" ] && mv "$f" "$P/"
    done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') H seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage233/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') stage233/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} --train-rows $HALF --seed $SEED" \
    > "$A/logs/$RUN.log"
python "$D/stage233/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" --train-rows "$HALF" \
    --seed "$SEED" >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
grep -qF "training rows: 560 of 1121 from $HALF (sha256 $HALF_SHA)" "$A/logs/$RUN.log" \
    || { echo "$RUN's log does not name the half"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage233/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage233/export233.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_H_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
grep -q '^gauge recomputed over 560 listed training rows of 1121' "$O/logs/export_H_s$SEED.log" \
    || { echo "the export did not recompute the gauge over the half"; exit 1; }
# Step 10,000 (equal passes per subject: H's 560 subjects at 10,000 steps against CV's 1,121 at 20,000), exported the
# same way from a folder holding the run's report and that checkpoint.
K=$A/runs/${RUN}_step10k
mkdir -p "$K"
cp "$A/runs/$RUN/report.json" "$K/report.json"
cp "$A/runs/$RUN/model_10000.pt" "$K/model.pt"
python "$D/stage233/export233.py" "$O/exports_10k" "$K" > "$O/logs/export10k_H_s$SEED.log" 2>&1
test -f "$O/exports_10k/${RUN}_step10k.npz" || { echo "missing export: $O/exports_10k/${RUN}_step10k.npz"; exit 1; }
grep -q '^gauge recomputed over 560 listed training rows of 1121' "$O/logs/export10k_H_s$SEED.log" \
    || { echo "the step-10,000 export did not recompute the gauge over the half"; exit 1; }
# CV's step-10,000 checkpoint (described), from stage 220's kept checkpoints, by stage 220's own export.
CK=$O/cv_runs_10k/${CV}_step10k
mkdir -p "$CK"
cp "$A/runs/$CV/report.json" "$CK/report.json"
cp "$A/runs/$CV/model_10000.pt" "$CK/model.pt"
PYTHONPATH=$P220 python -c "import warm; assert warm.__file__.endswith('/stage220/warm.py'), warm.__file__; print('CV export imports', warm.__file__)"
PYTHONPATH=$P220 python "$D/stage220/export220.py" "$O/cv_exports_10k" "$CK" > "$O/logs/export10k_CV_s$SEED.log" 2>&1
test -f "$O/cv_exports_10k/${CV}_step10k.npz" || { echo "missing export: $O/cv_exports_10k/${CV}_step10k.npz"; exit 1; }
echo DONE > "$O/DONE_H_s$SEED"
echo "$(date '+%F %T') H seed $SEED DONE"
