#!/bin/bash
# Stage 404 (rules: causal/stage404/RULES.md) inside one Run:ai V100: one 2 mm contrastive run, stage 333's S command in one of four set-ups.
#   bash out/burden_feasibility_20261102/stage404/job_train404.sh tune|final A|B|C|D SEED
# tune: seed 42, 20,000 steps on stage 353's tuning scans (180 people left out), its code at the end. final: the chosen set-up (never A) on all the training people, seeds 42, 1, 2, its code at 20,000.
# Every set-up runs this stage's trainer copy (warm.py; check_copy404.txt): A with the new options left out, B --lr 3e-4, C --tau 0.05, D --batch-size 64 with 63 neighbours.
# Stage 353's job, adapted: saved every 1,000 steps, a pod that starts again goes on from there. Always exits 0 (Run:ai would start the pod again); the last line says how it ended.
# S404_* shorten or redirect a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S404_ADNI:-$D/adni}
H=$D/stage404 O=$A/stage404
ROUND=${1:-} ARM=${2:-} SEED=${3:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$ARM" in A | B | C | D) ;; *) stop "no set-up $ARM" ;; esac
STEPS=${S404_STEPS:-20000}
case "$ROUND $SEED" in
    "tune 42") BANK=$A/stage353/s353_tune TAG=tune_$ARM EXTRA=s404tune_ ;;
    "final 42" | "final 1" | "final 2") BANK=$A/bank_n4_96 TAG=final_s$SEED EXTRA=s404_ ;;
    *) stop "no such run: $ROUND, seed $SEED" ;;
esac
EVERY=${S404_EVERY:-2000} SAVE=${S404_SAVE:-1000} REBUILD=${S404_REBUILD:-500} PAUSE=${S404_PAUSE:-30}
for pair in stage404/RULES.md:8fe9b5713b4b stage404/tune404.py:bd3817bfd640 stage404/whole404.py:e4ab24261a38 stage404/warm.py:0b6b681387e7 stage353/tune353.py:bf10407b0845 stage333/whole333.py:6d8974e37ec5 \
    stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 \
    stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
[ -e "$O/STOP" ] && stop "the stage was stopped"
if [ "$ROUND" = final ]; then
    [ "$ARM" != A ] && [ "$(cat "$O/CHOICE" 2> /dev/null)" = "$ARM" ] || stop "the choice is not $ARM, or it is A"
fi
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted} || stop "no folder"
S=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED # stage 333's S of this seed
case "$ARM" in
    A) KIND=codebatch SET=(--code-neighbours 31) ;;
    B) KIND=codebatch_lr3e4 SET=(--code-neighbours 31 --lr 3e-4) ;;
    C) KIND=codebatch_tau05 SET=(--code-neighbours 31 --tau 0.05) ;;
    D) KIND=codebatch_b64 SET=(--code-neighbours 63 --batch-size 64) ;;
esac
RUN=adni_n4_96_${EXTRA}${KIND}_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED
# S's flags (stage 333's COMMON and --jitter 1.5), with the set-up's
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" "${SET[@]}" --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 404, $ROUND, set-up $ARM, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }
[ -s "$BANK/train_ids.npy" ] || stop "no scans at $BANK"
[ -s "$A/runs/$S/report.json" ] || stop "S's report is not there"

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$O/logs/$RUN.log" "$O/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$O/logs/$RUN.log" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole404.py train, stage404/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        bash "$D/stage301/run_resumable.sh" "$O/logs/$RUN.log" "$O/runs/$RUN" "$O/preempted" -- \
        python "$H/whole404.py" train "$BANK" "$O/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone'; do
    grep -qa "$line" "$O/logs/$RUN.log" || stop "$TAG: its log lacks: $line"
done
said=$(PYTHONPATH=$D/stage353 python "$H/tune404.py" run "$O/runs/$RUN/report.json" "$O/logs/$RUN.log" "$A/runs/$S/report.json" "$ROUND" "$ARM" "$SEED" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) \
    || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-400)"
echo "$(date '+%F %T') trained; $said"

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
said=$(PYTHONPATH=$D/stage353 python "$H/tune404.py" people "$O/exports/$name.npz" "$ROUND" "$BANK" 2>&1) || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-300)"
ln -sfn "$name.npz" "$O/exports/${TAG}_$STEPS.npz"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG"
