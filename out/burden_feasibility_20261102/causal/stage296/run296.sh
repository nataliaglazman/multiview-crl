#!/bin/bash
# Stage 296 on the PC (rules in causal/stage296/NOTES.md, written 21 Dec 15:11 before anything was built). Run
# detached; the PID goes to run.pid.
#   train-w: waits until the GPU is free of stage 293 (its ten logs end in DONE, or its script and stage 286's have
#            gone; both PIDs are read only) and fewer than three programs hold the GPU. Then W9's ten runs, five
#            side by side (3 CPU threads each), then W11's. A run whose log ends in DONE is skipped; a run that did
#            not finish is run once more.
#   train-r: gate M again, then Rn's ten runs and Rr's, the same way (no wait for stage 293).
#   score:   waits while another scoring runs on the PC; bundles every finished run (trained and untrained,
#            bundle296.py); score296.py read -> run/read.txt.
# The command is stage 277's E10 command but for the bank, the width, the seed, the neighbours (Rr) and
# --keep-checkpoints, which only saves each evaluation's weights (amendment of 21 Dec, before any run).
#   bash out/burden_feasibility_20261102/causal/stage296/run296.sh train-w score
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage296
[ $# -gt 0 ] || { echo "name the steps: train-w, train-r, score"; exit 1; }
[ "${DRY:-0}" = 1 ] || echo $$ > $S/run.pid
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
WARM=$D/causal/stage267/warm.py
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s283l
L=$D/bank_causal_nofield_fixedpos_s283l

name() { # name ARM SEED
    case $1 in
        w9) echo "${P}_codebatch_predict0_c9_20k_s$2" ;;
        w11) echo "${P}_codebatch_predict0_c11_20k_s$2" ;;
        rn) echo "${P}_g09_codebatch_predict0_c8_20k_s$2" ;;
        rr) echo "${P}_g09_nb1999_codebatch_predict0_c8_20k_s$2" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

settings() { # settings ARM -> bank units neighbours
    case $1 in
        w9) echo "$L 9 31" ;;
        w11) echo "$L 11 31" ;;
        rn) echo "${L}_g09 8 31" ;;
        rr) echo "${L}_g09 8 1999" ;;
    esac
}

wait_gpu() {
    local q=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos p293 p286 all alive apps s n
    p293=$(cat $D/causal/stage293/run.pid 2> /dev/null)
    p286=$(cat $D/causal/stage286/run.pid 2> /dev/null)
    while :; do
        all=1
        for s in 166 167 168 169 170; do
            for n in ${q}_g10_codebatch_predict0_c8_20k_s$s ${q}_g09_nb1999_codebatch_predict0_c8_20k_s$s; do
                grep -qx DONE $D/logs/$n.log 2> /dev/null || all=0
            done
        done
        alive=0
        if [ -n "$p293" ] && [ -r /proc/$p293/cmdline ] && grep -qa run293 /proc/$p293/cmdline; then alive=1; fi
        if [ -n "$p286" ] && [ -r /proc/$p286/cmdline ] && grep -qa run286 /proc/$p286/cmdline; then alive=1; fi
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
        if { [ $all = 1 ] || [ $alive = 0 ]; } && [ "$apps" -lt 3 ]; then break; fi
        echo "$(date '+%F %T') waiting for the GPU (stage 293's ten runs done: $all; its or stage 286's script alive: $alive; programs on the GPU: $apps)"
        sleep 300
    done
    echo "$(date '+%F %T') the GPU is free"
}

train() { # train ARM...
    local attempt arm bank units nb half s n cmd gpu
    [ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
    export PYTHONPATH=$BASE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    for attempt in 1 2; do
        for arm in "$@"; do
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
                    if [ -e $D/runs/$n ] && ! grep -q "stage 296" $D/logs/$n.log 2> /dev/null; then
                        echo "$D/runs/$n exists and is not this stage's"; exit 1
                    fi
                    [ $attempt = 2 ] && echo "$(date '+%F %T') running $n once more"
                    rm -rf "${D:?}/runs/$n"
                    echo "$(date '+%F %T') start $n"
                    { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 296, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } \
                        > $D/logs/$n.log 2>&1 &
                done
                wait
            done
        done
    done
    [ "${DRY:-0}" = 1 ] && return
    for arm in "$@"; do
        for s in 6 7 8 9 10 11 12 13 14 15; do
            n=$(name $arm $s)
            grep -qx DONE $D/logs/$n.log || { echo "$(date '+%F %T') NOT FINISHED: $n"; exit 1; }
        done
    done
    echo "$(date '+%F %T') trained: $*"
}

for step in "$@"; do
case $step in
train-w)
    [ "${DRY:-0}" = 1 ] || wait_gpu
    train w9 w11
    ;;
train-r)
    $PY $S/mask296.py check g09 || { echo "gate M fails"; exit 1; }
    train rn rr
    ;;
score)
    TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py|read286\.py|read293\.py|rules293\.py'
    while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
        echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir -p $S/bundles $S/run $S/logs
    made=0
    for arm in w9 w11 rn rr; do
        for s in 6 7 8 9 10 11 12 13 14 15; do
            n=$(name $arm $s)
            grep -qx DONE $D/logs/$n.log 2> /dev/null || continue
            for kind in trained untrained; do
                if [ $kind = trained ]; then out=$S/bundles/$n.npz; else out=$S/bundles/$n.floor.npz; fi
                [ -f $out ] && continue
                PYTHONPATH=$D/causal/stage267:$BASE OMP_NUM_THREADS=4 $PY $S/bundle296.py $D/runs/$n $out \
                    $([ $kind = untrained ] && echo --untrained) > $S/logs/bundle_${kind}_${arm}_s$s.log 2>&1 \
                    || { echo "FAILED: bundle $kind $arm s$s"; exit 1; }
                made=$((made + 1))
            done
        done
    done
    echo "$(date '+%F %T') $made bundles made; reading"
    PYTHONPATH=$BASE $PY $S/score296.py read --workers 6 > $S/logs/read.log 2>&1 || { echo "FAILED: read (see $S/logs/read.log)"; exit 1; }
    echo "$(date '+%F %T') STAGE 296 SCORED"
    ;;
*) echo "unknown step $step"; exit 1 ;;
esac
done
