#!/bin/bash
# Stage 321 inside one Run:ai A100 (rules: causal/stage321/NOTES.md, written before this code and any run): one seed, the
# five cells side by side with three CPU threads each: S on the scans of size r00, and F at r90, r60, r30 and r00.
#   bash out/burden_feasibility_20261102/stage321/job_train.sh SEED
# Per cell: the paper's 10-unit recipe through pair321.py, which serves the pairs of two visits, under stage 301's trainer
# copy, which saves its state every 1,000 steps, so a run that Run:ai stops continues from its last save.
# The job always exits 0: a non-zero exit makes Run:ai start the pod again without a word. Its last line says how it ended.
# S321_* shorten or redirect a test (mock321.sh); no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
H=$D/stage321 BANK=$D/bank_causal_nofield_fixedpos VISITS=${S321_VISITS:-$D/stage321/visits}
STEPS=${S321_STEPS:-20000} EVERY=${S321_EVERY:-2000} SAVE=${S321_SAVE:-1000} REBUILD=${S321_REBUILD:-500}
PAUSE=${S321_PAUSE:-30} GPU=${S321_GPU:-A100} CELLS=${S321_CELLS:-S_r00 F_r90 F_r60 F_r30 F_r00}
SEED=${1:?usage: job_train.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case " 66 67 68 69 70 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for pair in stage321/pair321.py:136014d2677e stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 \
    stage301/resume301.py:da1d4f253b04; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -n 1)
case "$gpu" in *"$GPU"*) ;; *) stop "the GPU is $gpu, not an $GPU" ;; esac
[ -s "$VISITS/READY321.json" ] || stop "no READY321.json in $VISITS: the second visits are not all there"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONWARNINGS=ignore
export PYTHONPATH=$D/stage301:$D:out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1_04 --code-batches "$REBUILD" --code-neighbours 31 --residual --jitter 2 --rotate 3
    --patch-weight 0 --content-units 10 --contrastive-loss-type infonce --predict-weight 1 ${S321_FLAGS:-})
mkdir -p "$D"/{runs,logs} "$H/aside"
echo "$(date '+%F %T') START stage 321, seed $SEED, cells $CELLS on $(hostname) ($gpu)"

one() {  # ARM_SIZE
    local arm=${1%_*} size=${1#*_} name log run tries=0 status=0
    name=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_visits_$1_codebatch_predict1_c10_20k_a100_s$SEED
    log=$D/logs/$name.log run=$D/runs/$name
    until grep -qax DONE "$log" 2> /dev/null && [ -e "$run/report.json" ]; do
        [ $tries -ge 2 ] && { echo "$1: the trainer stopped twice (last status $status)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $name on $(hostname) ($gpu): pair321.py $arm $size, stage301/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --seed $SEED --resume-every $SAVE" \
            PY=python bash "$D/stage301/run_resumable.sh" "$log" "$run" "$H/aside" -- \
            python "$H/pair321.py" "$arm" "$size" "$VISITS" "$BANK" "$run" cold "$STEPS" "$EVERY" "${FLAGS[@]}" \
            --seed "$SEED" --resume-every "$SAVE"
        status=$?
    done
    echo "$(date '+%F %T') $1: done"
}

declare -A pid
for cell in $CELLS; do
    one "$cell" & pid[$cell]=$!
    [ -z "${S321_ONE_AT_A_TIME:-}" ] || wait "${pid[$cell]}"
done
failed=""
for cell in $CELLS; do wait "${pid[$cell]}" || failed="$failed $cell"; done
[ -z "$failed" ] || stop "seed $SEED, cells$failed"
echo "$(date '+%F %T') JOB DONE seed $SEED"
