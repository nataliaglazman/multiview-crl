#!/bin/bash
# Stage 418, attempt L (rules: RULES_L.md) inside one Run:ai V100: one network. Stage 415's job script with the aim added and the repeat of old steps taken out.
#   bash out/burden_feasibility_20261102/stage418p31/job_train418p31.sh 31 SEED     attempt 31b: each code says its own scan as it is, before the move
# The run is saved every 1,000 steps (a pod that starts again goes on from there); then its check and its codes. At most 110 minutes of a graphics card over all its starts.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S415_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S415_ADNI:-$D/adni} BANK=${S415_BANK:-$D/adni/bank_n4_96}
STEPS=${S415_STEPS:-20000} EVERY=${S415_EVERY:-1250} SAVE=${S415_SAVE:-1000} REBUILD=${S415_REBUILD:-500} LIMIT=${S415_LIMIT:-6600}
H=$D/stage418p31 O=$A/stage418p
ARM=${1:?ARM} SEED=${2:?SEED} 
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42 | 1 | 2) ;; *) stop "unsupported seed $SEED" ;; esac
case "$ARM" in 31) TAG=aimlocal418_small256w0_stillown IN=local ;; *) stop "unknown arm $ARM" ;; esac
IN=$O/targets_$IN.npz
JOB=$ARM$SEED
AT=${S415_AT:-20000}
export S415_BOXES=$A/stage212/parcels212.npz
(cd "$H" && sha256sum -c --quiet frozen_p31.sha256) || stop "a frozen file changed"
for pair in stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
(cd "$O" && sha256sum -c --quiet "$(basename "$IN").sha256") || stop "the targets are missing or changed"
[ "$(sha256sum "$S415_BOXES" | cut -c1-12)" = "${S415_BOXES_SHA:-9d7f0db99139}" ] || stop "other boxes than stage 212's"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 418, attempt L, arm $ARM, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_$JOB" ] && { echo "$(date '+%F %T') JOB DONE $JOB (done before this start)"; exit 0; }
[ -s "$O/rest31.npz" ] || [ -n "${S415_ADNI:-}" ] || PYTHONPATH=$H:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$D/adni/stage115/vendor python "$H/runl418.py" rest "$A" "$O/rest31.npz" 2>&1 | tail -n 1 | cut -c1-200
[ -s "$O/rest31.npz" ] || stop "the people without measures are not named"
used=$(cat "$O/seconds_$JOB" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$JOB.new" && mv "$O/seconds_$JOB.new" "$O/seconds_$JOB"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$JOB: its $LIMIT s of graphics card are used up"

S=adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s$SEED      # stage 415's run
S=${S/_small256w4/}      # stage 333's
RUN=adni_n4_96_codebatch_predict0_${TAG}_c512_20k_j1p5_aeenc_scanonly_s$SEED
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ -e "$A/runs/$RUN.stopped" ] && stop "$JOB: rule 6 stopped the run: $(cat "$A/runs/$RUN.stopped")"
    [ $tries -ge 2 ] && stop "$JOB: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$JOB: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): runl418.py train targets, warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/runl418.py" train "$IN" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^aim of stage 418: ' '^input: the scan alone' '^small matches: '; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$JOB: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/runl418.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/$JOB.json" 2>&1) || stop "$JOB: gate 7: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $AT; do
    name=${RUN}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$JOB.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "$JOB: no good export at step $step: $(tail -n 1 "$O/logs/export_$JOB.log" | cut -c1-160)"
done
n=$(cat "$A/logs/$RUN.log" "$O"/logs/*_"$JOB".log "$O/curves/$JOB.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$JOB: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$JOB"
echo "$(date '+%F %T') JOB DONE $JOB, $((used + SECONDS)) s of graphics card in all"
