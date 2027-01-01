#!/bin/bash
# Stage 338's six new runs (rules in causal/stage338/NOTES.md, approved 25 Dec 2026 before any of them): the 1 mm, 512-unit
# contrastive network (R, stage 276's R1 job) and its autoencoder (P, stage 313's P1 job), with new seeds. Trainers, flags and
# stopping rule unchanged. Exports each at its own stopping step, and P at its partner's step too if R has finished; otherwise
# the scoring job makes that export. A job that Run:ai moves goes on from its last checkpoint. In Run:ai:
#   bash out/burden_feasibility_20261102/stage338/job_train338.sh R|P SEED      (SEED 3, 4 or 5)
# Stage 313's job_width.sh and job_rebuild.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage338
ARM=${1:?usage: job_train338.sh ARM SEED}
SEED=${2:?usage: job_train338.sh ARM SEED}
case " 3 4 5 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
LAST=20000 EVERY=2000 BANK=$A/bank_n4_192 TAG=${ARM}_s$SEED
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage313/warm.py dce3bcec9fd4
check $D/stage276/warm.py 7722db0a2a5e
check $D/stage276/export276.py 1e1537ea7743
check $D/stage90/adni_width.py 04369a9e05ec
check $D/stage313/stop313.py 490fb94a02f9
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --resume --fifth-conv --seed "$SEED")
LINES=("fifth convolution: the map is 6^3 cells" "input: the scan alone" "backbone: stage 157's autoencoder encoder per view, edge 192 code units 512")
case "$ARM" in
    R) T=stage276; KIND=contrastive; NET=aeenc5 ;;
    P) T=stage313; KIND=rebuild; NET=aerecon5; FLAGS+=(--recon-only --one-scan-type-at-a-time)
       LINES+=("reconstruction only (stage 222 A" "one scan type at a time") ;;
    *) echo "REFUSED: unsupported arm: $ARM"; exit 2 ;;
esac
name() { echo "adni_n4_192_codebatch_predict0_c512_20k_j3_$1_scanonly_s$SEED"; }
RUN=$(name $NET)
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/ckpt" "$O/stops" "$A/runs" "$A/logs"
LOG=$A/logs/$RUN.log
if [ -e "$O/DONE_$TAG" ]; then echo "$RUN is already done"; exit 0; fi
echo "$(date '+%F %T') $TAG on $(hostname): $RUN; gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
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
        echo "$(date '+%F %T') $T/warm.py $BANK cold $LAST $EVERY ${FLAGS[*]}" > "$LOG"
    fi
    PYTHONPATH=$D/$T:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
        python "$D/$T/warm.py" "$BANK" "$A/runs/$RUN" cold "$LAST" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
    grep -q '^DONE' "$LOG" || { echo "$RUN did not finish training"; exit 1; }
fi
for line in "${LINES[@]}"; do grep -qF "$line" "$LOG" || { echo "$RUN: the log lacks: $line"; exit 1; }; done
if [ "$ARM" = P ] && grep -q '^resumed after step' "$LOG"; then
    [ "$(grep -c '^resumed after step' "$LOG")" = "$(grep -c '^resumed the decoders too' "$LOG")" ] \
        || { echo "$RUN: a restart did not bring the decoders back"; exit 1; }
fi
STEP=$(python "$D/stage313/stop313.py" "$A/runs/$RUN/report.json" $KIND "$LAST" "$EVERY")
echo "$STEP" > "$O/stops/$TAG.txt"
bash $D/stage338/export338.sh "$RUN" "$STEP"
if [ "$ARM" = P ] && [ -s "$O/stops/R_s$SEED.txt" ]; then bash $D/stage338/export338.sh "$RUN" "$(cat "$O/stops/R_s$SEED.txt")"; fi
echo DONE > "$O/DONE_$TAG"
echo "$(date '+%F %T') $TAG DONE, own stopping step $STEP"
