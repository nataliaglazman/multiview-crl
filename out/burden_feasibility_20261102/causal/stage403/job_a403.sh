#!/bin/bash
# Stage 403 inside one Run:ai V100 (rules: causal/stage403/RULES.md): stage 352's region autoencoder (seed 42) on some regions of the 1 mm ADNI scans with 64 code numbers in place of 32.
#   bash out/burden_feasibility_20261102/stage403/job_a403.sh 42 gPP...
# Stage 352's job_train352.sh, written by make_jobs403.py; changed: --content-units 64, the runs' names (c64) and their folder (adni/stage403), and the codes are exported at every kept step (2,000 to 20,000),
# so that this job needs no contrastive partner: the reading job checks each run against its partner (curve352.py) and takes the partner's stop. Always exits 0; the last line says how it ended.
# S352_* shorten or redirect a rehearsal; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S352_ADNI:-$D/adni} BANK=${S352_BANK:-$D/adni/bank_n4_192} COARSE=${S352_COARSE:-$D/adni/bank_n4_96}
STEPS=${S352_STEPS:-20000} EVERY=${S352_EVERY:-2000} SAVE=${S352_SAVE:-1000} REBUILD=${S352_REBUILD:-500}
PAUSE=${S352_PAUSE:-30}
H=$D/stage352 O=$A/stage403 CUTS=${S352_CUTS:-$A/stage330/boxes}
ARM=F16
SEED=${1:?usage: job_train352.sh SEED gPP...}
shift
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case " 42 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for pair in stage403/RULES.md:06de77df2dba stage352/regions352.py:eb1bd3d5bdab stage352/curve352.py:ee7f90a0f50d stage330/window330.py:4ae52d88c660 stage330/maps330.npz:2b634e72aabc stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 \
    stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$CUTS/../DONE_cut" ] || stop "the regions are not cut"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted}
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 64 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --recon-only)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 403 (autoencoder, 64 code numbers), seed $SEED, regions $* on $(hostname); gpu $gpu"

trained() { grep -qax DONE "$O/logs/$1.log" 2> /dev/null && [ -e "$O/runs/$1/report.json" ]; }

good_export() {  # FILE STEP: the file loads, holds 64 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 64 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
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
    [ ${#left[@]} = 0 ] || PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$H/regions352.py" export "$ARM" "$p" "$CUTS" \
        "$O/exports" "${left[@]}" >> "$O/logs/export_A64_${p}_s$SEED.log" 2>&1
    for k in "$@"; do good_export "$O/exports/${run}_step$(printf %05d "$k").npz" "$k" || return 1; done
}

one() {  # REGION
    local p=$1 run mark tries=0 status stops
    run=adni_n4_192_${ARM}_${p}_codebatch_predict0_c64_20k_j3_aerecon_scanonly_s$SEED mark=$O/DONE_A64_${p}_s$SEED
    [ -e "$mark" ] && { echo "$ARM $p s$SEED: done before this start"; return 0; }
    until trained "$run"; do
        [ $tries -ge 2 ] && { echo "$ARM $p s$SEED: the trainer stopped twice (last status $status)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): regions352.py train $ARM $p, stage301/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --seed $SEED --resume-every $SAVE" \
            PYTHONPATH=$D/stage301:$D/stage90:$D:$SHIM PY=python \
            bash "$D/stage301/run_resumable.sh" "$O/logs/$run.log" "$O/runs/$run" "$O/preempted" -- \
            python "$H/regions352.py" train "$ARM" "$p" "$CUTS" "$COARSE" "$BANK" "$O/runs/$run" cold "$STEPS" "$EVERY" \
            "${COMMON[@]}" --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    grep -qa "^arm $ARM region $p: .* gate M passes" "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no gate M line in its log"; return 1; }
    grep -qa '^input: the scan alone' "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no scan-only line in its log"; return 1; }
    grep -qa '^reconstruction only (stage 222 A' "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no line in its log that it only rebuilds"; return 1; }
    [ "$(ls "$O/runs/$run"/model_*.pt 2> /dev/null | wc -l)" -ge $((STEPS / EVERY)) ] || { echo "$ARM $p s$SEED: kept checkpoints are missing"; return 1; }
    stops=$(seq -s ' ' "$EVERY" "$EVERY" "$STEPS")
    export_steps "$p" "$run" $(printf '%s\n' $stops "$STEPS" | sort -nu) || { echo "$ARM $p s$SEED: an export failed"; return 1; }
    echo "$stops" > "$mark"
    echo "$(date '+%F %T') $ARM $p s$SEED: done, codes exported at steps $stops"
}

declare -A pid
for p in "$@"; do one "$p" & pid[$p]=$!; done
failed=""
for p in "$@"; do wait "${pid[$p]}" || failed="$failed $p"; done
[ -z "$failed" ] || stop "arm $ARM, seed $SEED, regions$failed"
echo "$(date '+%F %T') JOB DONE arm $ARM, seed $SEED, regions $*"
