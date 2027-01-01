#!/bin/bash
# Stage 368 inside one Run:ai V100 (rules: causal/stage368/NOTES.md): stage 330's F16 networks for some regions with the AMIGO people
# as extra training rows, seed 42, side by side, two CPU threads each; then each run's validation curve and stage 330's export of steps
# 20,000, 48,000 and the lowest held-out loss.
#   bash out/burden_feasibility_20261102/stage368/job_train.sh SEED gPP...
# A pod that Run:ai moves goes on from each run's last checkpoint. The minutes spent on the GPU are counted in adni/stage368/gpu_minutes over all
# starts, and at LIMIT the job ends itself: the owner is asked before 12 GPU hours. Always exits 0; the last line says how it ended.
# S368_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage368 S0=$D/stage330
STEPS=${S368_STEPS:-48000} MID=${S368_MID:-20000} EVERY=${S368_EVERY:-2000} REBUILD=${S368_REBUILD:-500} LIMIT=${S368_LIMIT:-700}
SEED=${1:?usage: job_train.sh SEED gPP...}; shift
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ "$SEED" = 42 ] || stop "only seed 42 is approved"
for pair in stage368/window368.py:9e89f91e16cb stage330/window330.py:4ae52d88c660 stage330/curve330.py:4159b12bc8f7 stage276/warm.py:7722db0a2a5e \
    stage276/recorded.env:9272848b5816 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/DONE_cut" ] || stop "the AMIGO regions are not cut"
source "$D/stage276/recorded.env"
KEEP=$A/stage276/extra_keep.npy EXTRA=$A/stage276/extra192 BANK=$A/bank_n4_192
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --extra-bank "$EXTRA" --extra-keep "$KEEP")
minutes() { cat "$O/gpu_minutes" 2> /dev/null || echo 0; }
[ "$(minutes)" -lt "$LIMIT" ] || stop "the limit of $LIMIT GPU minutes is used up; ask before going on"
echo "$(date '+%F %T') START stage 368, seed $SEED, regions $* on $(hostname); gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1); $(minutes) GPU minutes before"
main=$$
(while sleep 60; do
    echo $(($(minutes) + 1)) > "$O/gpu_minutes.new" && mv "$O/gpu_minutes.new" "$O/gpu_minutes"
    echo "$(date '+%F %T'), $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -n 1)" >> "$O/logs/gpu.csv"
    [ "$(minutes)" -lt "$LIMIT" ] || { touch "$O/LIMIT"; pkill -f "window368.py train .*/runs/adni_n4_192_F16_"; }
    kill -0 $main 2> /dev/null || exit
done) &
counter=$!
trap 'kill $counter 2> /dev/null' EXIT

good_export() {  # FILE STEP
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 32 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}

one() {  # REGION
    local p=$1 run log tries=0 stop_at k f out left=()
    run=adni_n4_192_F16_${p}_codebatch_predict0_c32_48k_j3_aeenc_scanonly_amigo_s$SEED log=$A/logs/$run.log
    [ -e "$O/DONE_${p}_s$SEED" ] && { echo "$p: done before this start"; return 0; }
    until grep -qax DONE "$log" 2> /dev/null && [ -e "$A/runs/$run/report.json" ]; do
        [ -e "$O/LIMIT" ] && { echo "$p: stopped at the limit"; return 1; }
        [ $tries -ge 2 ] && { echo "$p: the trainer stopped twice: $(tail -n 1 "$log" | cut -c1-200)"; return 1; }
        tries=$((tries + 1))
        if [ -e "$A/runs/$run" ] && [ ! -e "$A/runs/$run/resume.pt" ]; then  # stopped before its first checkpoint
            f=$A/preempted/${run}_$(date +%m%d_%H%M%S); mkdir -p "$f"; mv "$A/runs/$run" "$f/"; [ -e "$log" ] && mv "$log" "$f/"
        fi
        echo "$(date '+%F %T') $run on $(hostname): window368.py, stage276/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --seed $SEED; $([ -e "$A/runs/$run/resume.pt" ] && echo "continues" || echo "from step 0")" >> "$log"
        PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python "$D/stage368/window368.py" train "$p" "$A/stage330/boxes" "$O/boxes" "$A/bank_n4_96" "$A/stage246/extra/bank" \
            "$BANK" "$A/runs/$run" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --seed "$SEED" >> "$log" 2>&1
    done
    grep -qa "^arm F16 region $p: .* gate M passes on 16 people .*; on 16 extra people" "$log" || { echo "$p: no gate M line"; return 1; }
    grep -qa "^extra bank: .* (sha256 $X1_DIGEST); kept .* (sha256 $KEEP_SHA); training set " "$log" || { echo "$p: other extra people"; return 1; }
    grep -qa '^input: the scan alone' "$log" || { echo "$p: no scan-only line"; return 1; }
    stop_at=$(python "$S0/curve330.py" "$A/runs/$run/report.json" "$log" F16 "$p" "$SEED" "$STEPS" "$EVERY" "$O/curves/F16_${p}_s$SEED.json") \
        || { echo "$p: no complete validation curve"; return 1; }
    for k in $(printf '%s\n' "$MID" "$STEPS" "$stop_at" | sort -un); do
        f=$O/ckpt/${run}_step$(printf %05d "$k") out=$O/exports/${run}_step$(printf %05d "$k").npz
        good_export "$out" "$k" && continue
        rm -f "$out"; mkdir -p "$f" && cp "$A/runs/$run/report.json" "$f/report.json" || return 1
        ln -sfn "$(realpath "$A/runs/$run")/model_$(printf %05d "$k").pt" "$f/model.pt"
        left+=("$f")
    done
    [ ${#left[@]} = 0 ] || PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$S0/window330.py" export F16 "$p" "$A/stage330/boxes" "$O/exports" "${left[@]}" >> "$O/logs/export_${p}_s$SEED.log" 2>&1
    for k in "$MID" "$STEPS" "$stop_at"; do good_export "$O/exports/${run}_step$(printf %05d "$k").npz" "$k" || { echo "$p: the export of step $k failed"; return 1; }; done
    echo "$stop_at" > "$O/DONE_${p}_s$SEED"
    echo "$(date '+%F %T') $p: done, lowest held-out loss at step $stop_at; $(grep -a '^GPU memory' "$log" | tail -n 1)"
}

declare -A pid
for p in "$@"; do one "$p" & pid[$p]=$!; done
failed=""
for p in "$@"; do wait "${pid[$p]}" || failed="$failed $p"; done
[ -z "$failed" ] || stop "seed $SEED, regions$failed$([ -e "$O/LIMIT" ] && echo "; the limit of $LIMIT GPU minutes was reached, their last checkpoints are kept")"
echo "$(date '+%F %T') JOB DONE seed $SEED, regions $*; $(minutes) GPU minutes in all"
