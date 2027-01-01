#!/bin/bash
# Stage 443 (rules: causal/stage443/NOTES.md) inside one Run:ai V100 of 32 GB: one network at 1 mm with UNITS numbers a scan. Trained by the unchanged programs of stage 276 (one match) or 421 (with small matches).
#   bash out/burden_feasibility_20261102/stage443/job_train443.sh KIND UNITS SEED      KIND: one or small
# Gate P (once for each kind and seed: the first 500 steps of the saved 512-number run come out again); gate M (its seconds a step: the run must fit the time left); the run (saved every 1,000 steps: a pod that
# starts again goes on from there); gate T; its codes at step 20,000; the averages of its 8 mm layer (only kept). At most 26,700 s of a graphics card over all its starts. Written by make_jobs443.py.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S443_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S443_ADNI:-$D/adni} H=$D/stage443
O=$A/stage443
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
BANK=$A/bank_n4_192 STEPS=${S443_STEPS:-20000} EVERY=${S443_EVERY:-2000} REBUILD=${S443_REBUILD:-500} LIMIT=${S443_LIMIT:-26700}
KIND=${1:?KIND} UNITS=${2:?UNITS} SEED=${3:?SEED}
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
case "$KIND-$UNITS" in small-64|small-128|small-256|small-1024|one-1024) ;; *) stop "unsupported network $KIND $UNITS" ;; esac
export S421_BOXES=${S443_BOXFILE:-$D/stage421/boxes421.npz}
case "$KIND" in
    one) MID= WAY=(stage276/warm.py) FIRST=$D/stage276 ;;
    small) MID=small256w4_ WAY=(stage421/whole421.py train 4) FIRST=$D/stage421:$D/stage415 ;;
esac
me=${KIND}_c${UNITS}_s$SEED
for pair in stage443/NOTES.md:2ba8b6dcc7dd stage443/export443.py:662e06786c3b stage421/boxes421.npz:c991a818952a stage406/export406.py:33e2d72541cd stage400/export400.py:046193e35a76 stage384/export384.py:45f8d9f841ec stage443/check443.py:1eb60cb8fbe7 stage421/local421.py:9c544a9d9baa stage421/warm.py:24518f19c93e stage421/whole421.py:f14a84369798 stage415/local415.py:97ef4359c192 stage276/warm.py:7722db0a2a5e stage276/export276.py:1e1537ea7743 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
LOOK=$H:$D/stage406:$D/stage400:$D/stage384:$D:$SHIM
[ "$(sha256sum "$S421_BOXES" | cut -c1-12)" = "${S443_BOXES_SHA:-c991a818952a}" ] || stop "other boxes than stage 212's at 1 mm"
TRAIN_PATH=$FIRST:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 443, $me on $(hostname); gpu $gpu"
[ -e "$O/DONE_$me" ] && { echo "$(date '+%F %T') JOB DONE $me (done before this start)"; exit 0; }
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "$me: a card of $mem MiB is too small"
used=$(cat "$O/seconds_$me" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$me.new" && mv "$O/seconds_$me.new" "$O/seconds_$me"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
RUN=adni_n4_192_codebatch_predict0_${MID}c${UNITS}_20k_j3_aeenc5_scanonly_s$SEED
S=${RUN/_${MID}c${UNITS}_/_${MID}c512_}      # the saved partner with 512 numbers: stage 276's or stage 421's run
LOG=$A/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed "$SEED")
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

old=$O/repeat/${S/_c512_20k_/_c512_500_}_for_c$UNITS oldlog=$O/logs/repeat_$me.log gate=$O/repeat_${KIND}_s$SEED.json
if [ ! -e "$gate" ] || ! grep -q '"passes": true' "$gate"; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$old" cold 500 500 "${FLAGS[@]}" --content-units 512 > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "$me: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(python "$H/check443.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$gate" 2>&1) || stop "$me: $said"
    echo "$(date '+%F %T') $said"
    pace=$(grep -a 's/step' "$oldlog" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep')
    echo "$(date '+%F %T') gate M: $pace s a step; $(grep -a '^most memory' "$oldlog")"
    python -c "import sys; sys.exit(float('$pace') * $STEPS + 900 > $(left))" || stop "$me: gate M: at $pace s a step the run does not fit the $(left) s left; nothing trained"
    rm -rf "$old"
fi

tries=0
until trained "$LOG" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$me: the trainer stopped twice: $(tail -n 1 "$LOG" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    if [ -e "$A/runs/$RUN" ] && [ ! -e "$A/runs/$RUN/resume.pt" ]; then  # stopped before its first save
        P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S); mkdir -p "$P"; mv "$A/runs/$RUN" "$P/"; [ -e "$LOG" ] && mv "$LOG" "$P/"
        echo "$(date '+%F %T') nothing saved yet: moved to $P; training from step 0"
    fi
    if [ -e "$A/runs/$RUN/resume.pt" ]; then echo "$(date '+%F %T') going on after the last save" | tee -a "$LOG"
    else echo "$(date '+%F %T') $RUN on $(hostname) ($gpu): ${WAY[*]} $BANK cold $STEPS $EVERY ${FLAGS[*]} --content-units $UNITS" > "$LOG"; fi
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --content-units "$UNITS" >> "$LOG" 2>&1
done
for line in '^fifth convolution: the map is' '^input: the scan alone' "code units $UNITS\$"; do
    grep -qa "$line" "$LOG" || stop "$me: its log lacks: $line"
done
[ "$(grep -caE '^small matches: 256 boxes, 64 channels at 8 mm, .* weight 4.0' "$LOG")" -ge 1 ] && has=small || has=one
[ $has = "$KIND" ] || stop "$me: its log is of the other kind"
said=$(python "$H/check443.py" check "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$S/report.json" "$KIND" "$UNITS" "$SEED" "$STEPS" "$EVERY" "$O/curves/$me.json" 2>&1) || stop "$me: gate T: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == $STEPS and d['code_train'].shape[2] == $UNITS and np.isfinite(d['code_test']).all()))" "$1" 2> /dev/null
}
name=${RUN}_step$STEPS
if ! good_export "$O/exports/$name.npz"; then
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$me.log" 2>&1
    good_export "$O/exports/$name.npz" || stop "$me: no good export: $(tail -n 1 "$O/logs/export_$me.log" | cut -c1-160)"
fi
rm -f "$A/runs/$RUN/resume.pt"
# only kept, in no rule: a failure here is said and stops nothing
S443_LIMIT=600 PYTHONPATH=$LOOK python "$H/export443.py" layer "$A" "$O" "$S421_BOXES" "$RUN" > "$O/logs/layer_$me.log" 2>&1
echo "$(date '+%F %T') $(tail -n 1 "$O/logs/layer_$me.log" | cut -c1-160)"
n=$(cat "$LOG" "$O"/logs/*_"$me".log "$O/curves/$me.json" "$gate" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$me: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$me"
echo "$(date '+%F %T') JOB DONE $me, $((used + SECONDS)) s of graphics card in all"
