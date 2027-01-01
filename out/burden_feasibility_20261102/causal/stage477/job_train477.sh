#!/bin/bash
# Stage 477 (rules: RULES.md) inside one Run:ai V100: one network on the scans with 32 spots, stage 364's run with one extra task, 20,000 steps, then its codes at every saved step.
#   bash out/burden_feasibility_20261102/stage477/job_train477.sh ARM SEED        ARM A, B, C or D; SEED 1, 2 or 3
# It reads nothing. The run is saved every 1,000 steps (a pod that starts again goes on from there) and stopped after 110 minutes of graphics card over all its starts.
# Always exits 0; the last line says how it ended. S477_* shorten a rehearsal on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage477 O=$D/adni/stage477 B=$D/adni/stage355 BANK=$D/adni/stage355/bank_spots32
STEPS=${S477_STEPS:-20000} EVERY=${S477_EVERY:-2000} SAVE=${S477_SAVE:-1000} REBUILD=${S477_REBUILD:-500} LIMIT=${S477_LIMIT:-6600}
ARM=${1:?ARM} SEED=${2:?SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[[ "$ARM$SEED" =~ ^([ABC][123]|D1)$ ]] || stop "no such run: $ARM $SEED"
JOB=$ARM$SEED
export S415_BOXES=$A/stage212/parcels212.npz S477_TARGETS=$O
(cd "$H" && sha256sum -c --quiet frozen_2.sha256) || stop "a frozen file changed"
for pair in stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec \
    stage333/whole333.py:6d8974e37ec5 stage415/whole415.py:481097bb451e stage415/local415.py:97ef4359c192 stage415/warm.py:f08825ef319e stage418p/aim418.py:fe05ec311646 stage418p/fly418.py:299c41162b95 \
    stage418p31/aim418.py:a5887a0f0fba stage418p31/still31.py:c1dc4343b39a stage364/banks.sha256:d1ec770d34d4; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/STOP" ] && stop "the stage was stopped"
[ -e "$O/DONE_asked" ] || stop "step 1 has not passed"
[ "$ARM" != C ] || grep -q "^C IS TRAINED" "$O/asked.txt" || stop "step 1 does not allow arm C"
(cd "$B" && grep " bank_spots32/" "../../stage364/banks.sha256" | sha256sum --check --quiet --strict) > /dev/null 2>&1 || stop "the scans are not stage 364's"
[ "$(sha256sum "$S415_BOXES" | cut -c1-12)" = "${S477_BOXES_SHA:-9d7f0db99139}" ] || stop "other boxes than stage 212's"
if [ "$ARM" != B ]; then (cd "$O" && sha256sum -c --quiet targets_local.npz.sha256 targets_levels.npz.sha256) || stop "the tasks' patterns changed"; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${S477_THREADS:-8} OPENBLAS_NUM_THREADS=${S477_THREADS:-8} MKL_NUM_THREADS=${S477_THREADS:-8} PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
case $ARM in A) TASK=$D/stage418p:$D/stage418p31 ;; B) TASK=$D/stage415:$D/stage333 ;; *) TASK=$D/stage418p31:$D/stage418p ;; esac
TRAIN_PATH=$H:$TASK:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 477, arm $ARM, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_$JOB" ] && { echo "$(date '+%F %T') JOB DONE $JOB (done before this start)"; exit 0; }
used=$(cat "$O/seconds_$JOB" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$JOB.new" && mv "$O/seconds_$JOB.new" "$O/seconds_$JOB"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$JOB: its $LIMIT s of graphics card are used up"

RUN=$(python "$H/run477.py" name "$ARM" "$SEED") || stop "no name"
PARTNER=adni_n4_96_spots32_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED      # stage 364's
[ -e "$A/runs/$PARTNER/report.json" ] || stop "no run of stage 364 with this seed"
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
trained() { grep -qax DONE "$A/logs/$RUN.log" 2> /dev/null && [ -e "$A/runs/$RUN/report.json" ]; }
tries=0 status=0
until trained; do
    [ -e "$A/runs/$RUN.stopped" ] && stop "$JOB: check 1 stopped the run: $(cat "$A/runs/$RUN.stopped")"
    [ $tries -ge 2 ] && stop "$JOB: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$JOB: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): run477.py train $ARM, warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/run477.py" train "$ARM" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
case $ARM in B) lines=('^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' '^small matches: .* weight 4.0') ;; *) lines=("^stage 477, arm $ARM: " '^aim of stage 418: .* weight 4.0' '^input: the scan alone') ;; esac
for line in "${lines[@]}"; do grep -qa "$line" "$A/logs/$RUN.log" || stop "$JOB: its log lacks: $line"; done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/run477.py" check "$ARM" "$SEED" "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$PARTNER/report.json" "$STEPS" "$EVERY" "$O/curves/$JOB.json" 2>&1) || stop "$JOB: check 1: $(tail -n 1 <<< "$said" | cut -c1-300)"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP: the file loads, holds 512 numbers a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $(seq "$EVERY" "$EVERY" "$STEPS"); do
    name=${JOB}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$JOB.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "$JOB: no good export at step $step: $(tail -n 1 "$O/logs/export_$JOB.log" | cut -c1-160)"
done
n=$(cat "$A/logs/$RUN.log" "$O/logs/export_$JOB.log" "$O/curves/$JOB.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$JOB: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$JOB"
echo "$(date '+%F %T') JOB DONE $JOB, $((used + SECONDS)) s of graphics card in all"
