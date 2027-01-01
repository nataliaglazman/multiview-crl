#!/bin/bash
# Stage 418, attempt G1 (rules: RULES_I.md) inside one Run:ai V100: one seed. Stage 415's run on changed scans; its job script with the repeat of old steps taken out.
#   bash out/burden_feasibility_20261102/stage418i/job_train418i.sh ARM SEED     ARM: a three levels, usual moves; b scans as they are, no moves; c three levels, no moves; d three levels not turned up, no moves; e as c, people mixed; s three levels, the same move for both scans
# The run is saved every 1,000 steps (a pod that starts again goes on from there); then its check and its codes at four steps. At most 80 minutes of a graphics card over all its starts, 110 with mixing (a third pass a step).
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S415_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S415_ADNI:-$D/adni} BANK=${S415_BANK:-$D/adni/bank_n4_96}
STEPS=${S415_STEPS:-20000} EVERY=${S415_EVERY:-2000} SAVE=${S415_SAVE:-1000} REBUILD=${S415_REBUILD:-500} LIMIT=${S415_LIMIT:-4800}
H=$D/stage418i O=$A/stage418i IN=$A/stage418i/input
ARM=${1:?ARM} SEED=${2:?SEED} SAME=() MIX=()
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42 | 1 | 2) ;; *) stop "unsupported seed $SEED" ;; esac
case "$ARM" in a) TAG=lev418 MOVE=j1p5 ;; b) TAG=raw418 MOVE=j0 IN=asis ;; c) TAG=lev418 MOVE=j0 ;; d) TAG=pla418 MOVE=j0 IN=$A/stage418i/input_plain ;; e) TAG=lev418mix MOVE=j0 ;; s) TAG=lev418 MOVE=j1p5same SAME=(--shared-jitter) ;;
    *) stop "unknown arm $ARM" ;; esac
[[ $TAG = *mix ]] && MIX=(--imix) LIMIT=${S415_LIMIT:-6600}
SHIFT=1.5 TURN=3; [ $MOVE = j0 ] && SHIFT=0 TURN=0
JOB=$ARM$SEED
AT=${S415_AT:-2000 4000 8000 20000}
export S415_BOXES=$A/stage212/parcels212.npz
(cd "$H" && sha256sum -c --quiet frozen_i.sha256) || stop "a frozen file changed"
for pair in stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$IN" = asis ] || { [ -e "$IN/DONE" ] && (cd "$IN" && sha256sum -c --quiet scans.sha256); } || stop "the changed scans are missing or changed"
[ "$(sha256sum "$S415_BOXES" | cut -c1-12)" = "${S415_BOXES_SHA:-9d7f0db99139}" ] || stop "other boxes than stage 212's"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 418, attempt G1, arm $ARM, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_$JOB" ] && { echo "$(date '+%F %T') JOB DONE $JOB (done before this start)"; exit 0; }
used=$(cat "$O/seconds_$JOB" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$JOB.new" && mv "$O/seconds_$JOB.new" "$O/seconds_$JOB"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$JOB: its $LIMIT s of graphics card are used up"

S=adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s$SEED      # stage 415's run
RUN=adni_n4_96_codebatch_predict0_${TAG}_small256w4_c512_20k_${MOVE}_aeenc_scanonly_s$SEED
FLAGS=(--pool tail --t1key t1 --real --rotate $TURN --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter $SHIFT "${SAME[@]}" "${MIX[@]}")
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ -e "$A/runs/$RUN.stopped" ] && stop "$JOB: rule 5 stopped the run: $(cat "$A/runs/$RUN.stopped")"
    [ $tries -ge 2 ] && stop "$JOB: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$JOB: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): run418.py train input 4, warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/run418.py" train "$IN" 4 "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^scans of stage 418: ' '^input: the scan alone' '^small matches: .* weight 4.0'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$JOB: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/run418.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/$JOB.json" 2>&1) || stop "$JOB: gate 6: $said"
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
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$H/run418.py" export "$IN" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$JOB.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "$JOB: no good export at step $step: $(tail -n 1 "$O/logs/export_$JOB.log" | cut -c1-160)"
done
n=$(cat "$A/logs/$RUN.log" "$O"/logs/*_"$JOB".log "$O/curves/$JOB.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$JOB: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$JOB"
echo "$(date '+%F %T') JOB DONE $JOB, $((used + SECONDS)) s of graphics card in all"
