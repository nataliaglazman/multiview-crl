#!/bin/bash
# Stage 353 (rules: causal/stage353/NOTES.md) inside one Run:ai V100: one 2 mm autoencoder run.
#   bash out/burden_feasibility_20261102/stage353/job_train353.sh tune|final A|B|C SEED
# tune: 20,000 steps on the tuning scans (180 people left out), its code at the end. final: 40,000 steps on all the training people, its codes at 20,000, 30,000 and 40,000.
# Set-ups A and B run stage 301's trainer as stage 344's Q did; C runs this stage's copy with --lr 3e-4. Stage 344's job, adapted: saved every 1,000 steps, a pod that starts
# again goes on from there. Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S353_* shorten or redirect a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S353_ADNI:-$D/adni}
H=$D/stage353 O=$A/stage353
ROUND=${1:-} ARM=${2:-} SEED=${3:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$ARM" in A | B | C) ;; *) stop "no set-up $ARM" ;; esac
case "$ROUND $SEED" in
    "tune 42") STEPS=${S353_TUNE_STEPS:-20000} EXPORTS=${S353_TUNE_STEPS:-20000} BANK=$O/s353_tune LENGTH=20k TAG=tune_$ARM EXTRA=s353tune_ ;;
    "final 42" | "final 1" | "final 2") STEPS=${S353_STEPS:-40000} EXPORTS=${S353_EXPORTS:-20000 30000 40000} BANK=$A/bank_n4_96 LENGTH=40k TAG=final_s$SEED EXTRA= ;;
    *) stop "no such run: $ROUND, seed $SEED" ;;
esac
EVERY=${S353_EVERY:-2000} SAVE=${S353_SAVE:-1000} REBUILD=${S353_REBUILD:-500} PAUSE=${S353_PAUSE:-30}
for pair in stage353/tune353.py:bf10407b0845 stage353/whole353.py:29a39a67a551 stage353/warm.py:87efbcb4e239 stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 \
    stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 \
    stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
[ -e "$O/STOP" ] && stop "the stage was stopped"
if [ "$ROUND" = final ]; then
    [ "$(cat "$O/CHOICE" 2> /dev/null)" = "$ARM" ] || stop "the choice is not $ARM"
fi
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
Q=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s$SEED # stage 344's autoencoder
RUN_PATH=$D/stage333:$D/stage305:$D/stage90:$D:$SHIM START=$D/stage333/whole333.py TRAINER=stage301
case "$ARM" in
    A) KIND=codebatch BATCHES=(--code-batches "$REBUILD" --code-neighbours 31) ;;
    B) KIND=uniform BATCHES=(--uniform) ;;
    C) KIND=uniform_lr3e4 BATCHES=(--uniform --lr 3e-4) START=$H/whole353.py TRAINER=stage353 ;;
esac
RUN=adni_n4_96_${EXTRA}${KIND}_predict0_c512_${LENGTH}_j1p5_aerecon_scanonly_s$SEED
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    "${BATCHES[@]}" --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5 --recon-only)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 353, $ROUND, set-up $ARM, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }
[ -s "$BANK/train_ids.npy" ] || stop "no scans at $BANK"

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): $(basename "$START") train, $TRAINER/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$D/$TRAINER:$RUN_PATH PY=python \
        bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$START" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' '^reconstruction only (stage 222 A'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$TAG: its log lacks: $line"
done
said=$(python "$H/tune353.py" run "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$Q/report.json" "$ROUND" "$ARM" "$SEED" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) \
    || stop "$TAG: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $EXPORTS; do
    name=${RUN}_step$(printf %05d "$step")
    if ! good_export "$O/exports/$name.npz" "$step"; then
        rm -f "$O/exports/$name.npz"
        mkdir -p "$O/ckpt/$name"
        cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
        ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
        PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$TAG.log" 2>&1
        good_export "$O/exports/$name.npz" "$step" || stop "$TAG: no good export at step $step: $(tail -n 1 "$O/logs/export_$TAG.log" | cut -c1-160)"
    fi
    said=$(python "$H/tune353.py" people "$O/exports/$name.npz" "$ROUND" "$BANK" 2>&1) || stop "$TAG: $said"
    ln -sfn "$name.npz" "$O/exports/${TAG}_$step.npz"
done
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG"
