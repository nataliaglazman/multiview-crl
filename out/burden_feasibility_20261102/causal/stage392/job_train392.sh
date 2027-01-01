#!/bin/bash
# Stage 392 inside one Run:ai V100 (rules: causal/stage392/NOTES.md): stage 330's network and training on the leftovers of some regions, side by side, two CPU threads each.
#   bash out/burden_feasibility_20261102/stage392/job_train392.sh F16 1 gPP...
# Stage 330's job_train.sh, written by make_jobs392.py; changed: the folder of the regions, peel392.py around window330.py (gate M against the leftovers), the runs' names and folder, seed 1 alone, --imix (trainer/warm.py) and 18,000 steps,
# and no start without the word TRAIN. A run that Run:ai stops goes on from its last save. Always exits 0; the last line says how it ended. S330_* shorten a rehearsal; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S330_ADNI:-$D/adni} BANK=${S330_BANK:-$D/adni/bank_n4_192} COARSE=${S330_COARSE:-$D/adni/bank_n4_96}
STEPS=${S330_STEPS:-16000} EVERY=${S330_EVERY:-2000} SAVE=${S330_SAVE:-1000} REBUILD=${S330_REBUILD:-500}
PAUSE=${S330_PAUSE:-30}
H=$D/stage392 O=$A/stage392 CUTS=$A/stage392/boxes
ARM=${1:?usage: job_train.sh ARM SEED gPP...} SEED=${2:?usage: job_train.sh ARM SEED gPP...}
shift 2
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case " F16 " in *" $ARM "*) ;; *) stop "unsupported arm $ARM" ;; esac
case " 1 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for pair in stage392/peel392.py:88d48bcb2ac2 stage392/rules_frozen.md:dba0456fdbda stage330/curve330.py:4159b12bc8f7 stage330/maps330.npz:2b634e72aabc stage330/window330.py:4ae52d88c660 stage392/trainer/warm.py:980164f79e62 stage301/run_resumable.sh:66e1cef73170 \
    stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$(cat "$O/DONE_check" 2> /dev/null)" = TRAIN ] || stop "the check did not say TRAIN"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted}
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 32 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --imix)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 392, arm $ARM, seed $SEED, regions $* on $(hostname); gpu $gpu"

trained() { grep -qax DONE "$O/logs/$1.log" 2> /dev/null && [ -e "$O/runs/$1/report.json" ]; }

good_export() {  # FILE STEP: the file loads, holds 32 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 32 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}

export_steps() {  # REGION RUN STEP...: one export process for the steps still missing; step 0 is the untrained network
    local p=$1 run=$2 k f out left=()
    shift 2
    for k in "$@"; do
        f=$O/ckpt/${run}_step$(printf %05d "$k") out=$O/exports/${run}_step$(printf %05d "$k").npz
        good_export "$out" "$k" && continue
        rm -f "$out"
        mkdir -p "$f" && cp "$O/runs/$run/report.json" "$f/report.json" || return 1
        [ "$k" = 0 ] || ln -sfn "$(realpath "$O/runs/$run")/model_$(printf %05d "$k").pt" "$f/model.pt"
        left+=("$f")
    done
    [ ${#left[@]} = 0 ] || PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$H/peel392.py" export "$ARM" "$p" "$CUTS" \
        "$O/exports" "${left[@]}" >> "$O/logs/export_${ARM}_${p}_s$SEED.log" 2>&1
    for k in "$@"; do good_export "$O/exports/${run}_step$(printf %05d "$k").npz" "$k" || return 1; done
}

one() {  # REGION
    local p=$1 run mark tries=0 status stop_at
    run=adni_n4_192_${ARM}_${p}_left392_imix_codebatch_predict0_c32_16k_j3_aeenc_scanonly_s$SEED mark=$O/DONE_${ARM}_${p}_s$SEED
    [ -e "$mark" ] && { echo "$ARM $p s$SEED: done before this start"; return 0; }
    until trained "$run"; do
        [ $tries -ge 2 ] && { echo "$ARM $p s$SEED: the trainer stopped twice (last status $status)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): peel392.py train $ARM $p, stage392/trainer/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --seed $SEED --resume-every $SAVE" \
            PYTHONPATH=$H/trainer:$D/stage301:$D/stage90:$D:$SHIM PY=python \
            bash "$D/stage301/run_resumable.sh" "$O/logs/$run.log" "$O/runs/$run" "$O/preempted" -- \
            python "$H/peel392.py" train "$ARM" "$p" "$CUTS" "$COARSE" "$BANK" "$O/runs/$run" cold "$STEPS" "$EVERY" \
            "${COMMON[@]}" --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    grep -qa "^arm $ARM region $p: .* gate M passes" "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no gate M line in its log"; return 1; }
    grep -qa "^input of $p: the leftovers of stage 392" "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no line in its log that it read the leftovers"; return 1; }
    grep -qa '^i-Mix: one view mixed each step' "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no i-Mix line in its log"; return 1; }
    grep -qa '^input: the scan alone' "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no scan-only line in its log"; return 1; }
    stop_at=$(python "$D/stage330/curve330.py" "$O/runs/$run/report.json" "$O/logs/$run.log" "$ARM" "$p" "$SEED" "$STEPS" "$EVERY" \
        "$O/curves/${ARM}_${p}_s$SEED.json") || { echo "$ARM $p s$SEED: no complete validation curve"; return 1; }
    if [ "$stop_at" = "$STEPS" ]; then export_steps "$p" "$run" "$STEPS" 0; else export_steps "$p" "$run" "$stop_at" "$STEPS" 0; fi \
        || { echo "$ARM $p s$SEED: an export failed"; return 1; }
    echo "$stop_at" > "$mark"
    echo "$(date '+%F %T') $ARM $p s$SEED: done, stopping point $stop_at"
}

declare -A pid
for p in "$@"; do one "$p" & pid[$p]=$!; done
failed=""
for p in "$@"; do wait "${pid[$p]}" || failed="$failed $p"; done
[ -z "$failed" ] || stop "arm $ARM, seed $SEED, regions$failed"
echo "$(date '+%F %T') JOB DONE arm $ARM, seed $SEED, regions $*"
