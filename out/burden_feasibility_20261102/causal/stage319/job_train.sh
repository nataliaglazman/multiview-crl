#!/bin/bash
# Stage 319 inside one Run:ai V100 (rules: causal/stage319/NOTES.md, written before this code and any run): one seed, both
# arms side by side (S: T1 and FLAIR of the same visit; F: T1 of one visit, FLAIR of the other), two CPU threads each.
#   bash out/burden_feasibility_20261102/stage319/job_train.sh SEED
# Per arm: stage 272's R_stop command (stage 267's arm R; here 10,000 steps, evaluated every 250) through pair319.py, which serves the pairs of two visits, under
# stage 301's trainer copy, which saves its state every 1,000 steps, so a run that Run:ai stops continues from its last
# save. Then the validation curve (totals), and exports of the evaluation with the lowest held-out loss and of an
# untrained network: the bank's people, and both visits of everyone with two.
# The job always exits 0: a non-zero exit makes Run:ai start the pod again without a word. Its last line says how it ended.
# S319_* shorten or redirect a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S319_ADNI:-$D/adni} BANK=${S319_BANK:-$D/adni/bank_n4_96} VISITS=${S319_VISITS:-$D/adni/stage319/visits}
STEPS=${S319_STEPS:-10000} EVERY=${S319_EVERY:-250} SAVE=${S319_SAVE:-1000} REBUILD=${S319_REBUILD:-500}
PAUSE=${S319_PAUSE:-30}
H=$D/stage319 O=$A/stage319
SEED=${1:?usage: job_train.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case " 42 1 2 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for pair in stage319/pair319.py:d8373d9b4870 stage319/curve319.py:57eb170707e5 stage301/warm.py:74919e5963e4 \
    stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 319, seed $SEED, arms S and F on $(hostname); gpu $gpu"

trained() { grep -qax DONE "$A/logs/$1.log" 2> /dev/null && [ -e "$A/runs/$1/report.json" ]; }

good_export() {  # FILE STEP: both files load, hold 512 units a scan and record that step
    [ -f "$1" ] && [ -f "${1%.npz}_visits.npz" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d, v = np.load(sys.argv[1]), np.load(sys.argv[1][:-4] + '_visits.npz'); k = int(sys.argv[2])
ok = json.loads(str(d['meta']))['step'] == k and json.loads(str(v['meta']))['step'] == k
ok = ok and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()
sys.exit(not (ok and np.isfinite(v['code_visit1']).all() and np.isfinite(v['code_visit2']).all()))" "$1" "$2" 2> /dev/null
}

export_step() {  # RUN STEP export|untrained
    local f out
    f=$O/ckpt/$1_step$(printf %05d "$2") out=$O/exports/$1_step$(printf %05d "$2").npz
    good_export "$out" "$2" && return 0
    rm -f "$out" "${out%.npz}_visits.npz"
    mkdir -p "$f" && cp "$A/runs/$1/report.json" "$f/report.json" || return 1
    [ "$3" = untrained ] || ln -sfn "$(realpath "$A/runs/$1")/model_$(printf %05d "$2").pt" "$f/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$H/pair319.py" "$3" "$VISITS" "$O/exports" "$f" \
        >> "$O/logs/export_$1.log" 2>&1
    good_export "$out" "$2"
}

one() {  # ARM
    local arm=$1 run tries=0 status stop_at
    run=adni_visits_${arm}_codebatch_predict0_c512_10k_j3_aeenc_scanonly_s$SEED
    [ -e "$O/DONE_${arm}_s$SEED" ] && { echo "$arm s$SEED: done before this start"; return 0; }
    until trained "$run"; do
        [ $tries -ge 2 ] && { echo "$arm s$SEED: the trainer stopped twice (last status $status)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): pair319.py train $arm, stage301/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --seed $SEED --resume-every $SAVE" \
            PYTHONPATH=$D/stage301:$D/stage90:$D:$SHIM PY=python \
            bash "$D/stage301/run_resumable.sh" "$A/logs/$run.log" "$A/runs/$run" "$A/preempted" -- \
            python "$H/pair319.py" train "$arm" "$VISITS" "$BANK" "$A/runs/$run" cold "$STEPS" "$EVERY" "${COMMON[@]}" \
            --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    grep -qa "^arm $arm: .* gate 2 passes" "$A/logs/$run.log" || { echo "$arm s$SEED: no gate 2 line in its log"; return 1; }
    grep -qa '^input: the scan alone' "$A/logs/$run.log" || { echo "$arm s$SEED: no scan-only line in its log"; return 1; }
    stop_at=$(python "$H/curve319.py" "$A/runs/$run/report.json" "$arm" "$SEED" "$STEPS" "$EVERY" \
        "$O/curves/${arm}_s$SEED.json") || { echo "$arm s$SEED: no complete validation curve"; return 1; }
    export_step "$run" "$stop_at" export && export_step "$run" 0 untrained || { echo "$arm s$SEED: an export failed"; return 1; }
    echo "$stop_at" > "$O/DONE_${arm}_s$SEED"
    echo "$(date '+%F %T') $arm s$SEED: done, stopping point $stop_at"
}

declare -A pid
for arm in S F; do one "$arm" & pid[$arm]=$!; done
failed=""
for arm in S F; do wait "${pid[$arm]}" || failed="$failed $arm"; done
[ -z "$failed" ] || stop "seed $SEED, arms$failed"
echo "$(date '+%F %T') JOB DONE seed $SEED"
