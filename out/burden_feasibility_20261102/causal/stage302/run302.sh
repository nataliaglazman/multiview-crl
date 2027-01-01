#!/bin/bash
# Stage 302 on the PC (rules in causal/stage302/NOTES.md, written 21 Dec 23:58 before anything was built). Run
# detached; the PID goes to run.pid.
#   pilot LETTER: the rung's bank gates must pass (gates/LETTER/gates.json). Waits until stage 296's run script
#                 has ended (its PID is read only) and fewer than three programs hold the GPU. Then the pilot's five
#                 whole-brain runs at 11 units, seeds 16-20, side by side (3 CPU threads each). A run whose log ends
#                 in DONE is skipped; a run that did not finish is run once more. Then, once no other scoring runs
#                 on the PC, a trained and an untrained bundle per run (bundle302.py) and the pilot's read
#                 (score302.py pilot LETTER -> pilot/LETTER/read.txt).
# The command is stage 277's E10 command but for the bank, the width, the seed and --keep-checkpoints (as stage 296).
# Nothing here builds a bank, starts the test or trains a region arm.
#   bash out/burden_feasibility_20261102/causal/stage302/run302.sh pilot a
#   DRY=1 ... prints the training commands and does nothing else.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage302
[ $# = 2 ] && [ "$1" = pilot ] && { [ "$2" = a ] || [ "$2" = b ]; } || { echo "usage: run302.sh pilot a|b"; exit 1; }
letter=$2
[ "${DRY:-0}" = 1 ] || echo $$ > $S/run.pid
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
WARM=$D/causal/stage267/warm.py
BANK=$D/bank_causal_nofield_fixedpos_s302$letter
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302${letter}_codebatch_predict0_c11_20k
SEEDS="16 17 18 19 20"

"$PY" -I -c "
import json, sys
g = json.load(open('$S/gates/$letter/gates.json'))
sys.exit(0 if g['passes'] and g['brain_bar'] and g['letter'] == '$letter' else 1)" \
    || { echo "rung $letter: the bank gates do not pass (see $S/gates/$letter/gates.txt)"; exit 1; }
[ -s $BANK/bank302.json ] || { echo "$BANK is not built"; exit 1; }

wait_gpu() {
    local p296 alive apps
    p296=$(cat $D/causal/stage296/run.pid 2> /dev/null)
    while :; do
        alive=0
        if [ -n "$p296" ] && [ -r /proc/$p296/cmdline ] && grep -qa run296 /proc/$p296/cmdline; then alive=1; fi
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
        if [ $alive = 0 ] && [ "$apps" -lt 3 ]; then break; fi
        echo "$(date '+%F %T') waiting for the GPU (stage 296's run script alive: $alive; programs on the GPU: $apps)"
        sleep 300
    done
    echo "$(date '+%F %T') the GPU is free"
}

train() {
    local attempt s n cmd gpu
    [ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
    export PYTHONPATH=$BASE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    for attempt in 1 2; do
        for s in $SEEDS; do
            n=${P}_s$s
            cmd=("$PY" "$WARM" "$BANK" "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae
                --cut-residual --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3 --patch-weight 0
                --contrastive-loss-type infonce --predict-weight 0 --content-units 11 --seed "$s"
                --keep-checkpoints)
            if [ "${DRY:-0}" = 1 ]; then [ $attempt = 1 ] && echo "${cmd[*]}"; continue; fi
            if grep -qx DONE $D/logs/$n.log 2> /dev/null; then echo "skip $n (done)"; continue; fi
            if [ -e $D/runs/$n ] && ! grep -q "stage 302" $D/logs/$n.log 2> /dev/null; then
                echo "$D/runs/$n exists and is not this stage's"; exit 1
            fi
            [ $attempt = 2 ] && echo "$(date '+%F %T') running $n once more"
            rm -rf "${D:?}/runs/$n"
            echo "$(date '+%F %T') start $n"
            { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 302 pilot, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } \
                > $D/logs/$n.log 2>&1 &
        done
        wait
    done
    [ "${DRY:-0}" = 1 ] && return
    for s in $SEEDS; do
        n=${P}_s$s
        grep -qx DONE $D/logs/$n.log || { echo "$(date '+%F %T') NOT FINISHED: $n"; exit 1; }
    done
    echo "$(date '+%F %T') trained: the pilot on rung $letter"
}

score() {
    local TOOLS s n kind out made=0
    TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py|score30[0-9]\.py|read286\.py|read293\.py|rules293\.py'
    while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
        echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir -p $S/bundles $S/logs
    for s in $SEEDS; do
        n=${P}_s$s
        for kind in trained untrained; do
            if [ $kind = trained ]; then out=$S/bundles/$n.npz; else out=$S/bundles/$n.floor.npz; fi
            [ -f $out ] && continue
            PYTHONPATH=$D/causal/stage267:$BASE OMP_NUM_THREADS=4 $PY $S/bundle302.py $D/runs/$n $out \
                $([ $kind = untrained ] && echo --untrained) > $S/logs/bundle_${kind}_p${letter}_s$s.log 2>&1 \
                || { echo "FAILED: bundle $kind pilot $letter s$s"; exit 1; }
            made=$((made + 1))
        done
    done
    echo "$(date '+%F %T') $made bundles made; reading"
    PYTHONPATH=$BASE $PY $S/score302.py pilot $letter --workers 5 > $S/logs/pilot_$letter.log 2>&1 \
        || { echo "FAILED: the pilot's read (see $S/logs/pilot_$letter.log)"; exit 1; }
    echo "$(date '+%F %T') STAGE 302 PILOT $letter READ"
}

if [ "${DRY:-0}" = 1 ]; then train; exit 0; fi
wait_gpu
train
score
