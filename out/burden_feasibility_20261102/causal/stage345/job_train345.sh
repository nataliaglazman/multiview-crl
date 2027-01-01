#!/bin/bash
# Stage 345 inside one Run:ai V100 (rules: causal/stage345/NOTES.md): stage 330's region network on region g02 of the 1 mm ADNI scans with 4 spots drawn in. Four networks of
# one seed side by side, two CPU threads each: sharp and blurred scans, each with batches of similar people (alike) and with random ones.
#   bash out/burden_feasibility_20261102/stage345/job_train345.sh SEED [CONDITION...]          CONDITION: sharp_alike, blurred_alike, sharp_random, blurred_random (default: all)
# Written from stage 330's job_train.sh: the same command and trainer, reading the cuts with the spots through spots345.py. A run that Run:ai stops continues from its last
# save. Then its curve, and stage 330's export of every saved step (step 0 is the untrained network).
# The job always exits 0: a non-zero exit makes Run:ai start the pod again without a word. Its last line says how it ended. S345_* shorten a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage345 H=$D/stage345
BANK=$A/bank_n4_192 COARSE=$A/bank_n4_96 PLACE=$A/stage343/place.json
STEPS=${S345_STEPS:-20000} EVERY=${S345_EVERY:-2000} SAVE=${S345_SAVE:-1000} REBUILD=${S345_REBUILD:-500} PAUSE=${S345_PAUSE:-30}
SEED=${1:?usage: job_train345.sh SEED [CONDITION...]}; shift
[ $# -gt 0 ] || set -- sharp_alike blurred_alike sharp_random blurred_random
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case " 42 1 2 3 4 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for c in "$@"; do case "$c" in sharp_alike | blurred_alike | sharp_random | blurred_random) ;; *) stop "unsupported condition $c" ;; esac; done
for pair in stage345/spots345.py:224751617e1e stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 stage330/window330.py:4ae52d88c660 stage301/warm.py:74919e5963e4 \
    stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/DONE_plant" ] || stop "the spots are not drawn"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${S345_THREADS:-2} OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=${S345_THREADS:-2} PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32 --keep-checkpoints --backbone ae --cut-residual)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 345, seed $SEED, $* on $(hostname); gpu $gpu"

trained() { grep -qax DONE "$A/logs/$1.log" 2> /dev/null && [ -e "$A/runs/$1/report.json" ]; }

good_export() {  # FILE STEP: the file loads, holds 32 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 32 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}

export_steps() {  # ARM CONDITION RUN: one export process for the saved steps still missing
    local arm=$1 c=$2 run=$3 k f out left=()
    for k in $(seq 0 "$EVERY" "$STEPS"); do
        f=$O/ckpt/${run}_step$(printf %05d "$k") out=$O/exports/${run}_step$(printf %05d "$k").npz
        good_export "$out" "$k" && continue
        rm -f "$out"
        mkdir -p "$f" && cp "$A/runs/$run/report.json" "$f/report.json" || return 1
        [ "$k" = 0 ] || ln -sfn "$(realpath "$A/runs/$run")/model_$(printf %05d "$k").pt" "$f/model.pt"
        left+=("$f")
    done
    [ ${#left[@]} = 0 ] || PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage330/window330.py" export "$arm" g02 "$O/boxes" "$O/exports" "${left[@]}" >> "$O/logs/export_${c}_s$SEED.log" 2>&1
    for k in $(seq 0 "$EVERY" "$STEPS"); do good_export "$O/exports/${run}_step$(printf %05d "$k").npz" "$k" || return 1; done
}

one() {  # CONDITION
    local c=$1 kind=${1#*_} arm flag run mark tries=0 status stop_at batches
    case "$c" in sharp_*) arm=F16 ;; *) arm=B16 ;; esac
    if [ "$kind" = alike ]; then flag=codebatch batches=(--code-batches "$REBUILD" --code-neighbours 31); else flag=uniform batches=(--uniform); fi
    run=adni_n4_192_${arm}_g02_spots4_${kind}_${flag}_predict0_c32_20k_j3_aeenc_scanonly_s$SEED mark=$O/DONE_${c}_s$SEED
    [ -e "$mark" ] && { echo "$c s$SEED: done before this start"; return 0; }
    until trained "$run"; do
        [ $tries -ge 2 ] && { echo "$c s$SEED: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$run.log" | cut -c1-200)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): spots345.py train $arm, stage301/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} ${batches[*]} --seed $SEED --resume-every $SAVE" \
            PYTHONPATH=$D/stage301:$D/stage330:$D/stage340:$D/stage90:$D:$SHIM PY=python \
            bash "$D/stage301/run_resumable.sh" "$A/logs/$run.log" "$A/runs/$run" "$A/preempted" -- \
            python "$H/spots345.py" train "$arm" "$O/boxes" "$A/stage330/boxes" "$PLACE" "$COARSE" "$BANK" "$A/runs/$run" cold "$STEPS" "$EVERY" \
            "${COMMON[@]}" "${batches[@]}" --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    grep -qa "^arm $arm region g02, 4 spots: .* gate M passes .* gate S passes" "$A/logs/$run.log" || { echo "$c s$SEED: no line of the gates in its log"; return 1; }
    grep -qa '^input: the scan alone' "$A/logs/$run.log" || { echo "$c s$SEED: no scan-only line in its log"; return 1; }
    stop_at=$(PYTHONPATH=$D/stage330 python "$H/spots345.py" curve "$A/runs/$run/report.json" "$A/logs/$run.log" "$arm" "$kind" "$SEED" "$STEPS" "$EVERY" "$O/curves/${c}_s$SEED.json") \
        || { echo "$c s$SEED: no complete curve"; return 1; }
    export_steps "$arm" "$c" "$run" || { echo "$c s$SEED: an export failed"; return 1; }
    echo "$stop_at" > "$mark"
    echo "$(date '+%F %T') $c s$SEED: done, stopping point $stop_at"
}

declare -A pid
for c in "$@"; do one "$c" & pid[$c]=$!; done
failed=""
for c in "$@"; do wait "${pid[$c]}" || failed="$failed $c"; done
[ -z "$failed" ] || stop "seed $SEED:$failed"
echo "$(date '+%F %T') JOB DONE seed $SEED: $*"
