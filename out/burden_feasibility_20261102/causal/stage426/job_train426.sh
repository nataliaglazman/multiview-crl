#!/bin/bash
# Stage 426 inside one Run:ai V100 (rules: causal/stage426/RULES.md): stage 330's network and training (arm F16, seed 42) on four regions of the 1 mm ADNI scans, side by side, with one addition.
#   bash out/burden_feasibility_20261102/stage426/job_train426.sh S|T       S: small matches; T: fine-detail task (its patterns are made first, inside this job's time)
# From stage 416's job_train416.sh. A run that Run:ai stops goes on from its last save (every 500 steps). The job stops for good at 24,000 s (S) or 21,500 s (T) of the card over all its starts (AMENDMENT.md), and at once if a
# run's step 0 is not F16's. Always exits 0; the last line says how it ended. S426_* shorten a rehearsal; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni BANK=$D/adni/bank_n4_192 COARSE=$D/adni/bank_n4_96
STEPS=${S426_STEPS:-20000} EVERY=${S426_EVERY:-2000} SAVE=${S426_SAVE:-500} REBUILD=${S426_REBUILD:-500} PAUSE=${S426_PAUSE:-30}
H=$D/stage426 O=$A/stage426 CUTS=$A/stage330/boxes W=$D/stage330 ARM=${1:-} SEED=42
read -ra REGIONS <<< "${S426_REGIONS:-g03 g05 g09 g10}"
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$ARM" in
    S) NAME=own16w4 LIMIT=${S426_LIMIT:-24000} ;;
    T) NAME=fine16w4 LIMIT=${S426_LIMIT:-21500} ;;
    *) stop "unsupported arm $ARM" ;;
esac
(cd "$H" && sha256sum -c --quiet files.sha256) > /dev/null 2>&1 || stop "a file of stage 426 is not the tested one"
for pair in stage330/maps330.npz:2b634e72aabc stage330/window330.py:4ae52d88c660 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$A/stage330/DONE_cut" ] || stop "the regions are not cut"
f16() { echo "$A/runs/adni_n4_192_F16_$1_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42/report.json"; }  # REGION
for p in "${REGIONS[@]}"; do [ -s "$(f16 "$p")" ] || stop "F16's report of $p is not there"; done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore S426_BOXES=$H/boxes426.npz S426_STOP=$O/STOPPED_$ARM
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H/trainer:$H:$D/stage301:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted,tasks}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 426, arm $ARM ($STEPS steps), regions ${REGIONS[*]} on $(hostname); gpu $gpu"
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 32 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual)

[ -e "$S426_STOP" ] && stop "it was stopped for good: $(cut -c1-300 "$S426_STOP")"
used=$(cat "$O/seconds_$ARM" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$ARM.new" && mv "$O/seconds_$ARM.new" "$O/seconds_$ARM"; done) & clock=$!
trap 'kill $clock 2> /dev/null; echo $((used + SECONDS)) > "$O/seconds_$ARM"' EXIT
[ "$(left)" -gt 60 ] || stop "its $LIMIT s of the card are used up"

trained() { grep -qax DONE "$O/logs/$1.log" 2> /dev/null && [ -e "$O/runs/$1/report.json" ]; }

good_export() {  # FILE STEP: the file loads, holds 32 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 32 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}

export_last() {  # REGION RUN
    local p=$1 run=$2 step f out
    step=$(printf %05d "$STEPS") f=$O/ckpt/${run}_step$(printf %05d "$STEPS") out=$O/exports/${run}_step$(printf %05d "$STEPS").npz
    good_export "$out" "$STEPS" && return 0
    rm -f "$out"
    mkdir -p "$f" && cp "$O/runs/$run/report.json" "$f/report.json" && ln -sfn "$(realpath "$O/runs/$run")/model_$step.pt" "$f/model.pt" || return 1
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM timeout "$(left)" python "$W/window330.py" export F16 "$p" "$CUTS" "$O/exports" "$f" >> "$O/logs/export_${ARM}_$p.log" 2>&1
    good_export "$out" "$STEPS"
}

make_task() {  # REGION: gate G5
    [ -s "$O/tasks/$1.npz" ] && return 0
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/run426.py" task "$1" "$CUTS" "$BANK" "$O/tasks/$1.npz" > "$O/logs/task_$1.log" 2>&1 && [ -s "$O/tasks/$1.npz" ]
}

one() {  # REGION
    local p=$1 run mark tries=0 status=0 said
    run=adni_n4_192_F16_${p}_${NAME}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s$SEED mark=$O/DONE_${ARM}_$p
    [ -e "$mark" ] && { echo "$ARM $p: done before this start"; return 0; }
    until trained "$run"; do
        [ -e "$S426_STOP" ] && { echo "$ARM $p: the job stops"; return 1; }
        [ "$(left)" -gt 60 ] || { echo "$ARM $p: the job's $LIMIT s are used up"; return 1; }
        [ $tries -ge 2 ] && { echo "$ARM $p: the trainer stopped twice (last status $status)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): run426.py train $ARM $p, stage426/trainer/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --seed $SEED --resume-every $SAVE" \
            PYTHONPATH=$TRAIN_PATH PY=python S426_F16=$(f16 "$p") S426_TASK=$O/tasks/$p.npz \
            timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$O/logs/$run.log" "$O/runs/$run" "$O/preempted" -- \
            python "$H/run426.py" train "$ARM" "$p" "$CUTS" "$COARSE" "$BANK" "$O/runs/$run" cold "$STEPS" "$EVERY" "${COMMON[@]}" --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    grep -qa "^arm F16 region $p: .* gate M passes" "$O/logs/$run.log" || { echo "$ARM $p: no gate M line in its log"; return 1; }
    grep -qa '^input: the scan alone' "$O/logs/$run.log" || { echo "$ARM $p: no scan-only line in its log"; return 1; }
    said=$(python "$H/curve426.py" "$ARM" "$p" "$O/runs/$run/report.json" "$O/logs/$run.log" "$STEPS" "$EVERY" "$(f16 "$p")" "$O/curves/${ARM}_$p.json" 2>&1) \
        || { echo "$ARM $p: $(tail -n 1 <<< "$said" | cut -c1-400)"; return 1; }
    export_last "$p" "$run" || { echo "$ARM $p: the export failed"; return 1; }
    echo done > "$mark"
    echo "$(date '+%F %T') $ARM $p: done; $said"
}

side_by_side() {  # FUNCTION: all regions at once; prints those that failed
    local p failed="" ; declare -A pid
    for p in "${REGIONS[@]}"; do "$1" "$p" >&2 & pid[$p]=$!; done
    for p in "${REGIONS[@]}"; do wait "${pid[$p]}" || failed="$failed $p"; done
    echo "$failed"
}
exec 2>&1
if [ "$ARM" = T ]; then
    failed=$(side_by_side make_task)
    for p in "${REGIONS[@]}"; do grep -ah '^TASK' "$O/logs/task_$p.log" 2> /dev/null | cut -c1-1200; done
    if [ -n "$failed" ]; then
        for p in $failed; do echo "$p: $(tail -n 1 "$O/logs/task_$p.log" | cut -c1-300)"; done
        stop "G5: no patterns for$failed, nothing is trained"
    fi
    echo "$(date '+%F %T') the patterns are made, $((used + SECONDS)) s so far"
fi
failed=$(side_by_side one)
n=$(cat "$O"/logs/*"$NAME"*.log "$O"/logs/task_*.log "$O"/logs/export_"$ARM"_*.log "$O"/curves/"$ARM"_*.json 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "G4: the logs hold a subject ID ($n lines)"
[ -z "$failed" ] || stop "arm $ARM, regions$failed; $((used + SECONDS)) s of the card$([ -e "$S426_STOP" ] && echo "; $(cut -c1-300 "$S426_STOP")")"
echo "$(date '+%F %T') JOB DONE arm $ARM, regions ${REGIONS[*]}, $((used + SECONDS)) s of the card in all"
