#!/bin/bash
# Stage 302's test on the PC (rules in causal/stage302/NOTES.md, written 21 Dec 23:58 before anything was built).
# The user's OK: "Build and queue", 22 Dec. Run detached; the PID goes to test.pid.
#   train LETTER: the rung's pilot must have read "the rung is the test bank" and gate M must pass for the cube's
#                 masked bank. Waits until fewer than three programs hold the GPU. Then arm W (whole brain, 11
#                 units, 31-neighbour batches), arm Rn (the cube only, 8 units, 31 neighbours) and arm Rr (the cube
#                 only, 8 units, random batches), seeds 6-15 each, five runs side by side (3 CPU threads each).
#                 A run whose log ends in DONE is skipped; a run that did not finish is run once more.
#   score LETTER: waits while another scoring runs on the PC; a trained and an untrained bundle per finished run
#                 (bundle302.py); then test302.py read LETTER -> run/read.txt (gates, the control, R1-R4).
# The command is stage 277's E10 command but for the bank, the width, the seed, the neighbours (Rr) and
# --keep-checkpoints (as stage 296). Nothing here builds a bank or trains an addition.
#   bash out/burden_feasibility_20261102/causal/stage302/test302.sh a train score
#   DRY=1 ... prints the training commands and does nothing else.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage302
[ $# -ge 2 ] && { [ "$1" = a ] || [ "$1" = b ]; } || { echo "usage: test302.sh a|b train|score ..."; exit 1; }
letter=$1
shift
[ "${DRY:-0}" = 1 ] || echo $$ > $S/test.pid
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
WARM=$D/causal/stage267/warm.py
BANK=$D/bank_causal_nofield_fixedpos_s302$letter
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302$letter
ARMS="w rn rr"
ALL="6 7 8 9 10 11 12 13 14 15"

name() { # name ARM SEED
    case $1 in
        w) echo "${P}_codebatch_predict0_c11_20k_s$2" ;;
        rn) echo "${P}_cube_codebatch_predict0_c8_20k_s$2" ;;
        rr) echo "${P}_cube_nb1999_codebatch_predict0_c8_20k_s$2" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

settings() { # settings ARM -> bank units neighbours
    case $1 in
        w) echo "$BANK 11 31" ;;
        rn) echo "${BANK}_cube 8 31" ;;
        rr) echo "${BANK}_cube 8 1999" ;;
    esac
}

checks() {
    "$PY" -I -c "
import json, sys
g = json.load(open('$S/gates/$letter/gates.json'))
p = json.load(open('$S/pilot/$letter/scores.json'))
ok = g['passes'] and g['brain_bar'] and g['letter'] == '$letter'
ok = ok and all(c['passes'] for c in p['gates'].values()) and p['report']['rule'].startswith('the rung is the test bank')
sys.exit(0 if ok else 1)" || { echo "rung $letter: its bank gates or its pilot do not allow the test"; exit 1; }
    [ -s $BANK/bank302.json ] || { echo "$BANK is not built"; exit 1; }
    "$PY" $S/mask302.py check $letter cube || { echo "gate M fails"; exit 1; }
}

wait_gpu() {
    local apps
    while :; do
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
        [ "$apps" -lt 3 ] && break
        echo "$(date '+%F %T') waiting for the GPU (programs on the GPU: $apps)"
        sleep 300
    done
    echo "$(date '+%F %T') the GPU is free"
}

train() {
    local attempt arm bank units nb half s n cmd gpu
    [ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
    export PYTHONPATH=$BASE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    for attempt in 1 2; do
        for arm in $ARMS; do
            read -r bank units nb <<< "$(settings $arm)"
            for half in "6 7 8 9 10" "11 12 13 14 15"; do
                for s in $half; do
                    n=$(name $arm $s)
                    cmd=("$PY" "$WARM" "$bank" "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae
                        --cut-residual --code-batches 500 --code-neighbours "$nb" --jitter 2 --rotate 3 --patch-weight 0
                        --contrastive-loss-type infonce --predict-weight 0 --content-units "$units" --seed "$s"
                        --keep-checkpoints)
                    if [ "${DRY:-0}" = 1 ]; then [ $attempt = 1 ] && echo "${cmd[*]}"; continue; fi
                    if grep -qx DONE $D/logs/$n.log 2> /dev/null; then echo "skip $n (done)"; continue; fi
                    if [ -e $D/runs/$n ] && ! grep -q "stage 302" $D/logs/$n.log 2> /dev/null; then
                        echo "$D/runs/$n exists and is not this stage's"; exit 1
                    fi
                    [ $attempt = 2 ] && echo "$(date '+%F %T') running $n once more"
                    rm -rf "${D:?}/runs/$n"
                    echo "$(date '+%F %T') start $n"
                    { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 302 test, arm $arm, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } \
                        > $D/logs/$n.log 2>&1 &
                done
                wait
            done
        done
    done
    [ "${DRY:-0}" = 1 ] && return
    for arm in $ARMS; do
        for s in $ALL; do
            n=$(name $arm $s)
            grep -qx DONE $D/logs/$n.log || { echo "$(date '+%F %T') NOT FINISHED: $n"; exit 1; }
        done
    done
    echo "$(date '+%F %T') trained: the test on rung $letter ($ARMS)"
}

score() {
    local TOOLS arm s n kind out made=0
    TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py|score30[0-9]\.py|read286\.py|read293\.py|rules293\.py'
    while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
        echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir -p $S/bundles $S/logs $S/run
    for arm in $ARMS; do
        for s in $ALL; do
            n=$(name $arm $s)
            grep -qx DONE $D/logs/$n.log 2> /dev/null || continue
            for kind in trained untrained; do
                if [ $kind = trained ]; then out=$S/bundles/$n.npz; else out=$S/bundles/$n.floor.npz; fi
                [ -f $out ] && continue
                PYTHONPATH=$D/causal/stage267:$BASE OMP_NUM_THREADS=4 $PY $S/bundle302.py $D/runs/$n $out \
                    $([ $kind = untrained ] && echo --untrained) > $S/logs/bundle_${kind}_${arm}_s$s.log 2>&1 \
                    || { echo "FAILED: bundle $kind $arm s$s"; exit 1; }
                made=$((made + 1))
            done
        done
    done
    echo "$(date '+%F %T') $made bundles made; reading"
    [ -s $S/test302.py ] || { echo "$S/test302.py (the test's read) is not written"; exit 1; }
    PYTHONPATH=$BASE $PY $S/test302.py read $letter --workers 6 > $S/logs/test_$letter.log 2>&1 \
        || { echo "FAILED: the test's read (see $S/logs/test_$letter.log)"; exit 1; }
    echo "$(date '+%F %T') STAGE 302 TEST $letter READ"
}

if [ "${DRY:-0}" = 1 ]; then train; exit 0; fi
for step in "$@"; do
    case $step in
        train) checks; wait_gpu; train ;;
        score) score ;;
        *) echo "unknown step $step"; exit 1 ;;
    esac
done
