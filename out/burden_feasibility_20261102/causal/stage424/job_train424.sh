#!/bin/bash
# Stage 424 (rules: causal/stage424/RULES.md) inside one Run:ai V100: one 2 mm whole-brain run at a bigger batch.
#   bash out/burden_feasibility_20261102/stage424/job_train424.sh tune|final E|F|H SEED LIMIT     LIMIT: seconds of a graphics card over all its starts
# E, F: stage 404's set-up D (contrastive, look-alike batches) with 128 or 256 people a step; H: stage 353's set-up C (autoencoder, random batches, learning rate 3e-4) with 64.
# tune: seed 42, 20,000 steps on stage 353's tuning scans (180 people left out). final: the chosen set-up on all the training people, seeds 42, 1, 2; 20,000 steps, the autoencoder 40,000. The code at the end.
# Stage 404's job, adapted: stage 404's trainer unchanged, saved every 1,000 steps, a pod that starts again goes on from there. Always exits 0 (Run:ai would start the pod again); the last line says how it
# ended. If F's tuning run does not fit the card, F is dropped and that is not a failed job. S424_* shorten or redirect a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S424_ADNI:-$D/adni}
H=$D/stage424 O=$A/stage424
ROUND=${1:-} ARM=${2:-} SEED=${3:-} LIMIT=${4:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[[ $LIMIT =~ ^[1-9][0-9]*$ ]] || stop "no limit of seconds"
case "$ARM" in E | F) MODEL=contrastive STEPS=${S424_STEPS:-20000} LENGTH=20k ;; H) MODEL=autoencoder STEPS=${S424_STEPS:-20000} LENGTH=20k ;; *) stop "no set-up $ARM" ;; esac
case "$ROUND $SEED" in
    "tune 42") BANK=$A/stage353/s353_tune TAG=tune_$ARM EXTRA=s424tune_ ;;
    "final 42" | "final 1" | "final 2") BANK=$A/bank_n4_96 TAG=final_${ARM}_s$SEED EXTRA=s424_; [ "$ARM" != H ] || { STEPS=${S424_LONG:-40000}; LENGTH=40k; } ;;
    *) stop "no such run: $ROUND, seed $SEED" ;;
esac
EVERY=${S424_EVERY:-2000} SAVE=${S424_SAVE:-1000} REBUILD=${S424_REBUILD:-500} PAUSE=${S424_PAUSE:-30}
for pair in stage424/RULES.md:1f025ba581ca stage424/tune424.py:7e4ca0bc8111 stage424/saved424.txt:378875a2dced stage404/whole404.py:e4ab24261a38 stage404/warm.py:0b6b681387e7 stage353/tune353.py:bf10407b0845 \
    stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
[ -e "$O/STOP" ] && stop "the stage was stopped"
if [ "$ROUND" = final ]; then
    [ "$(cat "$O/CHOICE_$MODEL" 2> /dev/null)" = "$ARM" ] || stop "the choice for the $MODEL model is not $ARM"
fi
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted} || stop "no folder"
case "$ARM" in
    E) KIND=codebatch_b128 LOSS=aeenc SET=(--code-batches "$REBUILD" --code-neighbours 127 --batch-size 128) ;;
    F) KIND=codebatch_b256 LOSS=aeenc SET=(--code-batches "$REBUILD" --code-neighbours 255 --batch-size 256) ;;
    H) KIND=uniform_lr3e4_b64 LOSS=aerecon SET=(--uniform --lr 3e-4 --recon-only --batch-size 64) ;;
esac
case "$ROUND $MODEL" in # the run it must equal but for the batch size
    "tune contrastive") REF=stage404/runs/adni_n4_96_s404tune_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42/report.json ;;
    "final contrastive") REF=stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED/report.json ;;
    "tune autoencoder") REF=runs/adni_n4_96_s353tune_uniform_lr3e4_predict0_c512_20k_j1p5_aerecon_scanonly_s42/report.json ;;
    "final autoencoder") REF=runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s$SEED/report.json ;;
esac
RUN=adni_n4_96_${EXTRA}${KIND}_predict0_c512_${LENGTH}_j1p5_${LOSS}_scanonly_s$SEED
LOG=$O/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    "${SET[@]}" --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 424, $ROUND, set-up $ARM, seed $SEED, limit $LIMIT s, on $(hostname); gpu $gpu"
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }
[ "$TAG" = tune_F ] && [ -e "$O/DROPPED_F" ] && { echo "$(date '+%F %T') JOB DONE F does not fit the card"; exit 0; }
[ -s "$BANK/train_ids.npy" ] || stop "no scans at $BANK"
sum=$(awk -v f="$REF" '$1 == f {print $2}' "$H/saved424.txt")
[ -n "$sum" ] && [ "$(sha256sum "$A/$REF" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "the reference run's report is not the saved one"

used=$(cat "$O/seconds_$TAG" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
memory() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -dc 0-9; }
(   # counts the card's seconds, and the memory in use
    most=0 said=""
    while sleep "${S424_LOOK:-5}"; do
        echo $((used + SECONDS)) > "$O/seconds_$TAG.new" && mv "$O/seconds_$TAG.new" "$O/seconds_$TAG"
        now=$(memory); [ "${now:-0}" -gt "$most" ] && { most=$now; echo "$most" > "$O/memory_$TAG"; }
        [ -z "$said" ] && grep -qaE '^step +50 global' "$LOG" 2> /dev/null && { said=1; echo "$(date '+%F %T') $TAG: after the first 50 steps ${now:-?} MiB of the card's memory in use, most so far $most MiB"; }
    done
) & look=$!
trap 'kill $look 2> /dev/null' EXIT

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$LOG" "$O/runs/$RUN"; do
    if [ $tries -gt 0 ] && grep -qaE 'OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED' "$LOG"; then
        [ "$TAG" = tune_F ] || stop "$TAG: does not fit the card"
        grep -aE 'OutOfMemoryError|CUDA out of memory|ALLOC_FAILED' "$LOG" | tail -n 1 | cut -c1-300
        touch "$O/DROPPED_F"
        echo "$(date '+%F %T') JOB DONE F does not fit the card"; exit 0
    fi
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$LOG" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    [ "$(left)" -gt 0 ] || stop "$TAG: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole404.py train, stage404/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$D/stage404:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        timeout -k 60 "$(left)" bash "$D/stage301/run_resumable.sh" "$LOG" "$O/runs/$RUN" "$O/preempted" -- \
        python "$D/stage404/whole404.py" train "$BANK" "$O/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
    [ $status != 124 ] && [ $status != 137 ] || [ "$(left)" -gt 0 ] || stop "$TAG: its $LIMIT s of graphics card are used up"
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone'; do
    grep -qa "$line" "$LOG" || stop "$TAG: its log lacks: $line"
done
said=$(PYTHONPATH=$D/stage353 python "$H/tune424.py" run "$O/runs/$RUN/report.json" "$LOG" "$A/$REF" "$ROUND" "$ARM" "$SEED" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) \
    || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-400)"
grep -a 's/step' "$LOG" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep' > "$O/steptime_$TAG"
echo "$(date '+%F %T') trained; $said; $(cat "$O/steptime_$TAG") s a step; most memory of the card in use $(cat "$O/memory_$TAG" 2> /dev/null || echo '?') MiB"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
name=${RUN}_step$(printf %05d "$STEPS")
if ! good_export "$O/exports/$name.npz" "$STEPS"; then
    rm -f "$O/exports/$name.npz"
    mkdir -p "$O/ckpt/$name" && cp "$O/runs/$RUN/report.json" "$O/ckpt/$name/report.json" || stop "$TAG: no folder for the export"
    ln -sfn "$(realpath "$O/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$TAG.log" 2>&1
    good_export "$O/exports/$name.npz" "$STEPS" || stop "$TAG: no good export at step $STEPS: $(tail -n 1 "$O/logs/export_$TAG.log" | cut -c1-160)"
fi
said=$(PYTHONPATH=$D/stage353 python "$H/tune424.py" people "$O/exports/$name.npz" "$ROUND" "$BANK" 2>&1) || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-300)"
ln -sfn "$name.npz" "$O/exports/$TAG.npz"
echo $((used + SECONDS)) > "$O/seconds_$TAG"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG; $((used + SECONDS)) s of graphics card in all"
