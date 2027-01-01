#!/bin/bash
# Stage 416 inside one Run:ai V100 (rules: causal/stage416/RULES.md): stage 330's network and training (arm F16, seed 42) on some regions of the 1 mm ADNI scans, side by side, two CPU threads each.
#   bash out/burden_feasibility_20261102/stage416/job_train416.sh ARM gPP...
#   ARM L: goes on from F16's saved network at step 20,000 for 30,000 more steps.   ARM X: from step 0 with --imix, 50,000 steps.
# Stage 330's job_train.sh, written by make_jobs416.py; changed: the two arms, region416.py (window330.py around this stage's trainer copy), the runs' names and folder (adni/stage416), curve416.py (gate G2)
# and the steps that are exported. A run that Run:ai stops goes on from its last save. Always exits 0; the last line says how it ended. S416_* shorten a rehearsal; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni BANK=$D/adni/bank_n4_192 COARSE=$D/adni/bank_n4_96
EVERY=${S416_EVERY:-2000} SAVE=${S416_SAVE:-1000} REBUILD=${S416_REBUILD:-500} START=${S416_START:-20000} PAUSE=${S416_PAUSE:-30}
H=$D/stage416 O=$A/stage416 CUTS=$A/stage330/boxes W=$D/stage330
ARM=${1:?usage: job_train416.sh ARM gPP...} SEED=42
shift
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$ARM" in
    L) STEPS=${S416_STEPS:-30000} EXPORTS=${S416_EXPORTS:-10000 20000 30000} NAME=from20k_codebatch_predict0_c32_30k OWN=() ;;
    X) STEPS=${S416_STEPS:-50000} EXPORTS=${S416_EXPORTS:-20000 30000 40000 50000} NAME=imix_codebatch_predict0_c32_50k OWN=(--imix) ;;
    *) stop "unsupported arm $ARM" ;;
esac
[ $# -gt 0 ] || stop "no region"
declare -A SAVED=([g03]=f349b33028e6 [g05]=4d137bb1c679 [g09]=0cf4d26a0457 [g10]=e4dee3c6548d)  # F16's networks at step 20,000
for p in "$@"; do [ -n "${SAVED[$p]:-}" ] || stop "unsupported region $p"; done
f16() { echo "$A/runs/adni_n4_192_F16_$1_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42"; }  # REGION
for pair in stage416/RULES.md:a6fcb11b3cc7 stage416/region416.py:b6d1770ad5a8 stage416/curve416.py:62026847c1e1 stage416/trainer/warm.py:ef6da1720e1d stage330/maps330.npz:2b634e72aabc stage330/window330.py:4ae52d88c660 stage301/run_resumable.sh:66e1cef73170 \
    stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$A/stage330/DONE_cut" ] || stop "the regions are not cut"
for p in "$@"; do
    [ -s "$(f16 "$p")/report.json" ] || stop "F16's report of $p is not there"
    [ "$ARM" = X ] || [ "$(sha256sum "$(f16 "$p")/model_$(printf %05d "$START").pt" 2> /dev/null | cut -c1-12)" = "${SAVED[$p]}" ] || stop "F16's saved network of $p is not ${SAVED[$p]}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted}
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 32 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual "${OWN[@]}")
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 416, arm $ARM ($STEPS steps), regions $* on $(hostname); gpu $gpu"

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
    [ ${#left[@]} = 0 ] || PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$W/window330.py" export F16 "$p" "$CUTS" \
        "$O/exports" "${left[@]}" >> "$O/logs/export_${ARM}_$p.log" 2>&1
    for k in "$@"; do good_export "$O/exports/${run}_step$(printf %05d "$k").npz" "$k" || return 1; done
}

one() {  # REGION
    local p=$1 run mark tries=0 status said start=()
    [ "$ARM" = L ] && start=(--init-run "$(f16 "$p")/model_$(printf %05d "$START").pt")
    run=adni_n4_192_F16_${p}_${NAME}_j3_aeenc_scanonly_s$SEED mark=$O/DONE_${ARM}_$p
    [ -e "$mark" ] && { echo "$ARM $p: done before this start"; return 0; }
    until trained "$run"; do
        [ $tries -ge 2 ] && { echo "$ARM $p: the trainer stopped twice (last status $status)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): region416.py train F16 $p, stage416/trainer/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} ${start[*]} --seed $SEED --resume-every $SAVE" \
            PYTHONPATH=$H/trainer:$D/stage301:$D/stage90:$D:$SHIM PY=python \
            bash "$D/stage301/run_resumable.sh" "$O/logs/$run.log" "$O/runs/$run" "$O/preempted" -- \
            python "$H/region416.py" train F16 "$p" "$CUTS" "$COARSE" "$BANK" "$O/runs/$run" cold "$STEPS" "$EVERY" \
            "${COMMON[@]}" "${start[@]}" --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    grep -qa "^arm F16 region $p: .* gate M passes" "$O/logs/$run.log" || { echo "$ARM $p: no gate M line in its log"; return 1; }
    grep -qa '^input: the scan alone' "$O/logs/$run.log" || { echo "$ARM $p: no scan-only line in its log"; return 1; }
    said=$(python "$H/curve416.py" "$ARM" "$p" "$O/runs/$run/report.json" "$O/logs/$run.log" "$STEPS" "$EVERY" "$(f16 "$p")/report.json" "$(f16 "$p")/model_$(printf %05d "$START").pt" \
        "$O/curves/${ARM}_$p.json" "$START" 2>&1) || { echo "$ARM $p: $(tail -n 1 <<< "$said" | cut -c1-400)"; return 1; }
    # shellcheck disable=SC2086
    export_steps "$p" "$run" $EXPORTS || { echo "$ARM $p: an export failed"; return 1; }
    echo done > "$mark"
    echo "$(date '+%F %T') $ARM $p: done; $said"
}

declare -A pid
for p in "$@"; do one "$p" & pid[$p]=$!; done
failed=""
for p in "$@"; do wait "${pid[$p]}" || failed="$failed $p"; done
[ -z "$failed" ] || stop "arm $ARM, regions$failed"
echo "$(date '+%F %T') JOB DONE arm $ARM, regions $*"
