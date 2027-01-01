#!/bin/bash
# Stage 430 (rules: causal/stage430/NOTES.md) inside one Run:ai V100: stage 415's network (2 mm, 512 numbers a scan) with other small matches.
#   bash out/burden_feasibility_20261102/stage430/job_train430.sh SETTING SEED      SETTING: 64, 1024, avg or cell
# Gate P (once for each seed: this stage's program with stage 415's own 256 boxes gives the first 500 steps of its saved run), the run (saved every 1,000 steps: a pod that starts again goes on from
# there), gate T, its codes at step 20,000. At most 75 minutes of a graphics card over all its starts (cell: 110). Written by make_job430.py.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S430_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S430_ADNI:-$D/adni} BANK=${S430_BANK:-$D/adni/bank_n4_96}
STEPS=${S430_STEPS:-20000} EVERY=${S430_EVERY:-2000} SAVE=${S430_SAVE:-1000} REBUILD=${S430_REBUILD:-500}
H=$D/stage430 O=$A/stage430
SET=${1:?SETTING} SEED=${2:?SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
case "$SET" in 64|1024|avg) LIMIT=${S430_LIMIT:-4500} ;; cell) LIMIT=${S430_LIMIT:-6600} ;; *) stop "unsupported setting $SET" ;; esac
me=${SET}_s$SEED
export S430_BOXES=${S430_BOXFILE:-$H/boxes430.npz}
for pair in stage430/NOTES.md:70998dd2c143 stage430/local430.py:d30a119856e1 stage430/whole430.py:a8cafaeeeacc stage428/check428.py:7b982a31b34f stage415/local415.py:97ef4359c192 stage415/warm.py:f08825ef319e stage415/whole415.py:481097bb451e stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$(sha256sum "$S430_BOXES" | cut -c1-12)" = "${S430_BOXES_SHA:-00d93f42cc8e}" ] || stop "other boxes than the checked ones"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage415:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 430, $me on $(hostname); gpu $gpu"
[ -e "$O/DONE_$me" ] && { echo "$(date '+%F %T') JOB DONE $me (done before this start)"; exit 0; }
used=$(cat "$O/seconds_$me" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$me.new" && mv "$O/seconds_$me.new" "$O/seconds_$me"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"

RUN=adni_n4_96_codebatch_predict0_small${SET}w4_c512_20k_j1p5_aeenc_scanonly_s$SEED
S=${RUN/_small${SET}w4_/_small256w4_}      # stage 415's run of this seed
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

old=$O/repeat/${S/_c512_20k_/_c512_500_}_for_$SET oldlog=$O/logs/repeat_$me.log gate=$O/repeat_s$SEED.json
if [ ! -e "$gate" ] || ! grep -q '"passes": true' "$gate"; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole430.py" train 256 "$BANK" "$old" cold 500 500 "${FLAGS[@]}" --content-units 512 > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "$me: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(python "$D/stage428/check428.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$gate" 2>&1) || stop "$me: $said"
    echo "$(date '+%F %T') $said"; rm -rf "$old"
fi

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$me: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole430.py train $SET, stage415/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --content-units 512 --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/whole430.py" train "$SET" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --content-units 512 --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' 'code units 512$' '^small matches: .* weight 4.0' "^stage 430 setting $SET: "; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$me: its log lacks: $line"
done
said=$(python "$D/stage428/check428.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" small 512 "$SEED" "$STEPS" "$EVERY" "$O/curves/$me.json" 2>&1) || stop "$me: gate T: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP UNITS
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == int(sys.argv[3]) and np.isfinite(d['code_test']).all()))" "$1" "$2" "$3" 2> /dev/null
}
for step in "$STEPS"; do
    name=${RUN}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" 512 && continue
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$me.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" 512 || stop "$me: no good export at step $step: $(tail -n 1 "$O/logs/export_$me.log" | cut -c1-160)"
done
n=$(cat "$A/logs/$RUN.log" "$O"/logs/*_"$me".log "$O/curves/$me.json" "$gate" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$me: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$me"
echo "$(date '+%F %T') JOB DONE $me, $((used + SECONDS)) s of graphics card in all"
