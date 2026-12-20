#!/bin/bash
# Stage 276 training (rules in causal/stage276/NOTES.md, written 20 Dec before any of its runs): one arm and seed of
# scan-only E512 (stage 267's R job) with the AMIGO people as extra training rows, or the 1 mm reference:
#   A2  2 mm, ADNI's training split + stage 246's extra bank (near-duplicates dropped), 48,000 steps, read at 20k and 48k
#   R1  1 mm, the fifth convolution, ADNI's training split alone, 20,000 steps, read at 20k
#   A1  1 mm, the fifth convolution, ADNI's training split + the 1 mm extra bank (same rows kept), 48,000 steps
# Trains with this stage's copy (stage276/warm.py; check_copy276.txt) with --resume, so a run Run:ai restarts continues
# after its last checkpoint; exports each read step with export276.py from a folder holding the run's report and that
# checkpoint as model.pt. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage276/job_train.sh ARM SEED     (ARM A2, R1 or A1)
# Stage 267's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage276
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
EVERY=2000
KEEP=$O/extra_keep.npy
X2=$A/stage246/extra/bank
X1=$O/extra192
case "$ARM" in
    A2) BANK=$A/bank_n4_96; STEPS=48000; READS="20000 48000"; EXTRA=(--extra-bank "$X2" --extra-keep "$KEEP")
        RUN=adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s$SEED; X=$X2 ;;
    R1) BANK=$A/bank_n4_192; STEPS=20000; READS="20000"; EXTRA=(--fifth-conv)
        RUN=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s$SEED; X= ;;
    A1) BANK=$A/bank_n4_192; STEPS=48000; READS="20000 48000"; EXTRA=(--fifth-conv --extra-bank "$X1" --extra-keep "$KEEP")
        RUN=adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s$SEED; X=$X1 ;;
    *) echo "REFUSED: unsupported arm: $ARM"; exit 2 ;;
esac
WARM_SHA=7722db0a2a5e
EXPORT_SHA=1e1537ea7743
# Gate E: KEEP_SHA, X2_DIGEST and X1_DIGEST, recorded in causal/stage276/NOTES.md before submission from
# burden-s276-prep's report and copied with this script (submit_s276.sh checks both checksums).
KEEP_SHA=TBD X2_DIGEST=TBD X1_DIGEST=TBD
# shellcheck source=/dev/null
source "$D/stage276/recorded.env"
[ "$(sha256sum $D/stage276/warm.py | cut -c1-12)" = "$WARM_SHA" ] \
    || { echo "REFUSED: stage276/warm.py is not the checked copy $WARM_SHA"; exit 2; }
[ "$(sha256sum $D/stage276/export276.py | cut -c1-12)" = "$EXPORT_SHA" ] \
    || { echo "REFUSED: stage276/export276.py is not the checked $EXPORT_SHA"; exit 2; }
[ "$(sha256sum $D/stage90/adni_width.py | cut -c1-12)" = 04369a9e05ec ] \
    || { echo "REFUSED: stage90/adni_width.py is not 04369a9e05ec"; exit 2; }
if [ -n "$X" ]; then
    [ "$KEEP_SHA" != TBD ] && [ "$(sha256sum "$KEEP" | cut -c1-64)" = "$KEEP_SHA" ] \
        || { echo "REFUSED: $KEEP is not the recorded kept list $KEEP_SHA"; exit 2; }
    case "$ARM" in A2) DIGEST=$X2_DIGEST ;; A1) DIGEST=$X1_DIGEST ;; esac
    [ "$DIGEST" != TBD ] || { echo "REFUSED: the extra bank's digest is not recorded"; exit 2; }
    # The read step: the checkpoint nearest (1,121 + kept) / 1,121 x 20,000 must be this arm's last step.
    NEAREST=$(python -c "import numpy as np; n = len(np.load('$KEEP')); print(int(round((1121 + n) / 1121 * 10)) * 2000)")
    [ "$NEAREST" = "$STEPS" ] || { echo "REFUSED: equal passes fall at step $NEAREST, not $STEPS"; exit 2; }
fi
# E512's flags (stage 267's COMMON) with the residual cut (stage 267 R) and --resume.
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --resume)
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
LOG=$A/logs/$RUN.log
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage276/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
if [ -e "$LOG" ] && grep -q '^DONE' "$LOG"; then
    echo "$RUN finished training earlier; exporting"
else
    # A run restarted before its first checkpoint has a folder and no resume.pt: move it aside and start again.
    if [ -e "$A/runs/$RUN" ] && [ ! -e "$A/runs/$RUN/resume.pt" ]; then
        P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
        mkdir -p "$P"
        mv "$A/runs/$RUN" "$P/"
        if [ -e "$LOG" ]; then mv "$LOG" "$P/"; fi
        echo "$(date '+%F %T') $RUN had no checkpoint yet: moved to $P; training from step 0"
    fi
    if [ -e "$A/runs/$RUN/resume.pt" ]; then
        echo "$(date '+%F %T') resuming $RUN after its last checkpoint" | tee -a "$LOG"
    else
        echo "$(date '+%F %T') stage276/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} ${EXTRA[*]} --seed $SEED" > "$LOG"
    fi
    PYTHONPATH=$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
        python "$D/stage276/warm.py" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${COMMON[@]}" "${EXTRA[@]}" \
        --seed "$SEED" >> "$LOG" 2>&1
    grep -q '^DONE' "$LOG" || { echo "$RUN did not finish training"; exit 1; }
fi
if [ -n "$X" ]; then
    grep -q "^extra bank: .* (sha256 $DIGEST); kept .* (sha256 $KEEP_SHA); training set 1121 + " "$LOG" \
        || { echo "$RUN: the log does not name the recorded extra bank and kept list"; exit 1; }
fi
case "$ARM" in R1|A1) grep -q '^fifth convolution: the map is 6^3 cells' "$LOG" || { echo "$RUN: no fifth convolution line"; exit 1; } ;; esac
grep -q '^input: the scan alone' "$LOG" || { echo "$RUN: no scan-only line"; exit 1; }
export PYTHONPATH=$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python -c "import warm; assert warm.__file__.endswith('/stage276/warm.py'), warm.__file__; print('export imports', warm.__file__)"
for step in $READS; do
    k=$(( step / 1000 ))
    f=$A/runs/${RUN}_step${k}k
    mkdir -p "$f"
    cp "$A/runs/$RUN/report.json" "$f/report.json"
    cp "$A/runs/$RUN/model_$(printf %05d "$step").pt" "$f/model.pt"
    python "$D/stage276/export276.py" "$O/exports" "$f" >> "$O/logs/export_${ARM}_s$SEED.log" 2>&1
    test -f "$O/exports/${RUN}_step${k}k.npz" || { echo "missing export: $O/exports/${RUN}_step${k}k.npz"; exit 1; }
done
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
