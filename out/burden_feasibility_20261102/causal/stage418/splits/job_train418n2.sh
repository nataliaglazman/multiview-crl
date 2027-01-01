#!/bin/bash
# Stage 418, attempt M (rules: RULES_N2.md) inside one Run:ai V100: the usual contrastive network (stage 333's recipe) on the training people of a new split.   bash out/burden_feasibility_20261102/stage418n2/job_train418n2.sh a|b
# Saved every 1,000 steps (a pod that starts again goes on from there). At most 70 minutes of a graphics card over all its starts. Always exits 0; the last line says how it ended. S418_* shorten a test; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage418n2 O=$D/adni/stage418n2
STEPS=${S418_STEPS:-20000} EVERY=${S418_EVERY:-2000} SAVE=${S418_SAVE:-1000} REBUILD=${S418_REBUILD:-500} LIMIT=${S418_LIMIT:-4200}
SPLIT=${1:?SPLIT}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SPLIT" in a) SEED=42 ;; b) SEED=1 ;; *) stop "unknown split $SPLIT" ;; esac
(cd "$H" && sha256sum -c --quiet frozen_n2.sha256) || stop "a frozen file changed"
for pair in stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/logs/make.done" ] || stop "the splits are missing"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 418, attempt M, split $SPLIT, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_$SPLIT" ] && { echo "$(date '+%F %T') JOB DONE $SPLIT (done before this start)"; exit 0; }
used=$(cat "$O/seconds_$SPLIT" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$SPLIT.new" && mv "$O/seconds_$SPLIT.new" "$O/seconds_$SPLIT"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
BANK=$O/$SPLIT/bank_n4_96
RUN=adni_n4_96_codebatch_predict0_new418${SPLIT}_c512_20k_j1p5_aeenc_scanonly_s$SEED
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED")
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$SPLIT: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$SPLIT: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole333.py train, stage301/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --jitter 1.5 --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$D/stage333/whole333.py" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --jitter 1.5 --resume-every "$SAVE"
    status=$?
done
grep -qa '^whole scans, .* shifts of up to 1.5 voxels' "$A/logs/$RUN.log" && grep -qa '^input: the scan alone' "$A/logs/$RUN.log" || stop "$SPLIT: its log lacks a line on the scans"
low=$(python "$D/stage333/whole333.py" curve "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$SEED" "$STEPS" "$EVERY" "$O/curves/$SPLIT.json" 2>&1) || stop "$SPLIT: no complete curve: $low"
echo "$(date '+%F %T') trained; lowest held-out loss at step $low"
name=${RUN}_step$(printf %05d "$STEPS")
mkdir -p "$O/ckpt/$name"; cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$SPLIT.log" 2>&1
python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$O/exports/$name.npz" "$STEPS" || stop "$SPLIT: no good export: $(tail -n 1 "$O/logs/export_$SPLIT.log" | cut -c1-160)"
n=$(cat "$A/logs/$RUN.log" "$O"/logs/export_"$SPLIT".log "$O/curves/$SPLIT.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$SPLIT: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$SPLIT"
echo "$(date '+%F %T') JOB DONE $SPLIT, $((used + SECONDS)) s of graphics card in all"
