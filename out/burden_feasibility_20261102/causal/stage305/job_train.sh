#!/bin/bash
# Stage 305 inside one Run:ai V100 (rules: causal/stage305/NOTES.md, written before this code and any run): E's network on
# some of the 16 parcels of the ADNI scans, one seed, side by side, two CPU threads each.
#   bash out/burden_feasibility_20261102/stage305/job_train.sh SEED gPP...
# Per parcel: stage 288's command for the 32-unit whole-brain code (stage 267's R at 32 units) through region305.py,
# which zeroes the scans outside the parcel, under stage 301's trainer copy, which saves its state every 1,000 steps, so a
# run that Run:ai stops continues from its last save. Then the validation curve (aggregates), and exports of the
# checkpoint with the lowest held-out loss (stage 267's rule), of step 20,000 and of the untrained network.
# The job always exits 0: a non-zero exit makes Run:ai start the pod again without a word. Its last line says how it ended.
# S305_* shorten or redirect a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S305_ADNI:-$D/adni} BANK=${S305_BANK:-$D/adni/bank_n4_96}
STEPS=${S305_STEPS:-20000} EVERY=${S305_EVERY:-2000} SAVE=${S305_SAVE:-1000} REBUILD=${S305_REBUILD:-500}
PAUSE=${S305_PAUSE:-30}
H=$D/stage305 MAP=$D/stage305/geo16.npz O=$A/stage305
SEED=${1:?usage: job_train.sh SEED gPP...}
shift
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case " 42 1 2 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for pair in stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 \
    stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 32 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 305, seed $SEED, parcels $* on $(hostname); gpu $gpu"

trained() { grep -qax DONE "$A/logs/$1.log" 2> /dev/null && [ -e "$A/runs/$1/report.json" ]; }

good_export() {  # FILE STEP: the file loads, holds 32 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 32 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}

export_step() {  # PARCEL RUN STEP train|untrained
    local f out
    f=$O/ckpt/$2_step$(printf %05d "$3") out=$O/exports/$2_step$(printf %05d "$3").npz
    good_export "$out" "$3" && return 0
    rm -f "$out"
    mkdir -p "$f" && cp "$A/runs/$2/report.json" "$f/report.json" || return 1
    [ "$4" = untrained ] || ln -sfn "$(realpath "$A/runs/$2")/model_$(printf %05d "$3").pt" "$f/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$H/region305.py" "$4" "$1" "$MAP" "$O/exports" "$f" \
        >> "$O/logs/export_$1_s$SEED.log" 2>&1
    good_export "$out" "$3"
}

one() {  # PARCEL
    local p=$1 run tries=0 status stop_at
    run=adni_n4_96_geo16_${p}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s$SEED
    [ -e "$O/DONE_${p}_s$SEED" ] && { echo "$p s$SEED: done before this start"; return 0; }
    until trained "$run"; do
        [ $tries -ge 2 ] && { echo "$p s$SEED: the trainer stopped twice (last status $status)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): region305.py train $p, stage301/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --seed $SEED --resume-every $SAVE" \
            PYTHONPATH=$D/stage301:$D/stage90:$D:$SHIM PY=python \
            bash "$D/stage301/run_resumable.sh" "$A/logs/$run.log" "$A/runs/$run" "$A/preempted" -- \
            python "$H/region305.py" train "$p" "$MAP" "$BANK" "$A/runs/$run" cold "$STEPS" "$EVERY" "${COMMON[@]}" \
            --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    grep -qa "^parcel $p: .* gate M passes" "$A/logs/$run.log" || { echo "$p s$SEED: no gate M line in its log"; return 1; }
    grep -qa '^input: the scan alone' "$A/logs/$run.log" || { echo "$p s$SEED: no scan-only line in its log"; return 1; }
    stop_at=$(python "$H/curve305.py" "$A/runs/$run/report.json" "$A/logs/$run.log" "$p" "$SEED" "$STEPS" "$EVERY" \
        "$O/curves/${p}_s$SEED.json") || { echo "$p s$SEED: no complete validation curve"; return 1; }
    export_step "$p" "$run" "$stop_at" export && export_step "$p" "$run" "$STEPS" export \
        && export_step "$p" "$run" 0 untrained || { echo "$p s$SEED: an export failed"; return 1; }
    echo "$stop_at" > "$O/DONE_${p}_s$SEED"
    echo "$(date '+%F %T') $p s$SEED: done, stopping point $stop_at"
}

declare -A pid
for p in "$@"; do one "$p" & pid[$p]=$!; done
failed=""
for p in "$@"; do wait "${pid[$p]}" || failed="$failed $p"; done
[ -z "$failed" ] || stop "seed $SEED, parcels$failed"
echo "$(date '+%F %T') JOB DONE seed $SEED, parcels $*"
