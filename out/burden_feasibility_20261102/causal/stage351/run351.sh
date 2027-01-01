#!/bin/bash
# Stage 351 on the PC (rules in causal/stage351/NOTES.md, frozen in rules_frozen.md before anything was built). A copy of
# stage 296's run296.sh with two arms (h9, h11: its W9 and W11 on bank H). Other changes: runs at once is the number in the
# file at_once (read before each start; at most 5), and a run starts only with at least the number of GB in need_gb of
# memory free and 4 GB free on the GPU; training needs the bank gate as amended (gates/bank_gate_amended.txt); an unfinished run is reported
# and never retrained, unless named with RERUN=ARM_sSEED, e.g. h9_s7 (its first log and run are then kept aside); two memory settings of
# stage 326 that change no number. Finished runs are skipped, so the chain can be started again.
#   setsid nohup bash -c "$(cat run351.sh)" $PWD/run351.sh train-h score > run.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage351
[ $# -gt 0 ] || { echo "name the steps: train-h, score"; exit 1; }
[ "${DRY:-0}" = 1 ] || echo $$ > $S/run.pid
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
WARM=$D/causal/stage267/warm.py
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s283h
H=$D/bank_causal_nofield_fixedpos_s283h_s351

name() { # name ARM SEED
    case $1 in
        h9) echo "${P}_codebatch_predict0_c9_20k_s$2" ;;
        h11) echo "${P}_codebatch_predict0_c11_20k_s$2" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

settings() { # settings ARM -> bank units neighbours
    case $1 in
        h9) echo "$H 9 31" ;;
        h11) echo "$H 11 31" ;;
    esac
}

wait_room() {
    local free most need gpu said=
    while :; do
        most=$(cat $S/at_once); need=$(cat $S/need_gb)
        [ "$most" -le 5 ] || most=5
        free=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
        gpu=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ "$(jobs -rp | wc -l)" -lt "$most" ] && [ "$free" -ge "$need" ] && [ "$gpu" -ge 4000 ] && break
        [ -n "$said" ] || echo "$(date '+%F %T') waiting (running $(jobs -rp | wc -l) of $most, memory free $free GB of $need needed, GPU free $gpu MiB)"
        said=1
        sleep 20
    done
}

one() { # one NAME GPU COMMAND...
    local n=$1 gpu=$2 code; shift 2
    { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 351, warm.py cee2a4d38d02, ${*:2}"; "$@"; } > $D/logs/$n.log 2>&1
    code=$?
    echo "$(date '+%F %T') ended $n (exit $code)"
}

train() { # train ARM...
    local arm bank units nb s n cmd gpu
    [ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
    export PYTHONPATH=$BASE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
    export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    for arm in "$@"; do
        read -r bank units nb <<< "$(settings $arm)"
        for s in 6 7 8 9 10 11 12 13 14 15; do
            n=$(name $arm $s)
            cmd=("$PY" "$WARM" "$bank" "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae
                --cut-residual --code-batches 500 --code-neighbours "$nb" --jitter 2 --rotate 3 --patch-weight 0
                --contrastive-loss-type infonce --predict-weight 0 --content-units "$units" --seed "$s"
                --keep-checkpoints)
            if [ "${DRY:-0}" = 1 ]; then echo "${cmd[*]}"; continue; fi
            if grep -qx DONE $D/logs/$n.log 2> /dev/null; then echo "skip $n (done)"; continue; fi
            if [ -e $D/runs/$n ] || [ -e $D/logs/$n.log ]; then
                if [ "${RERUN:-}" = "${arm}_s$s" ]; then
                    mkdir -p $S/first_try
                    [ -e $S/first_try/$n ] && { echo "$n was already run again once"; exit 1; }
                    mv $D/runs/$n $S/first_try/$n; mv $D/logs/$n.log $S/first_try/$n.log
                    echo "$(date '+%F %T') running $n again (named by hand); the first try is in $S/first_try"
                else
                    echo "$(date '+%F %T') UNFINISHED, left as it is: $n"; continue
                fi
            fi
            wait_room
            echo "$(date '+%F %T') start $n"
            one "$n" "$gpu" "${cmd[@]}" &
            sleep 90  # its memory shows before the next start is decided
        done
    done
    [ "${DRY:-0}" = 1 ] && return
    wait
    echo "$(date '+%F %T') all runs have been tried: $*"
}

for step in "$@"; do
case $step in
train-h)
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(tail -1 $S/gates/bank_gate_amended.txt)" = "BANK MATCHES" ] || { echo "the bank gate has not passed"; exit 1; }
        echo 600 > /proc/self/oom_score_adj
    fi
    train h9 h11
    ;;
score)
    done20=0
    for arm in h9 h11; do for s in 6 7 8 9 10 11 12 13 14 15; do
        grep -qx DONE $D/logs/$(name $arm $s).log 2> /dev/null && done20=$((done20 + 1))
    done; done
    [ $done20 = 20 ] || { echo "$(date '+%F %T') NOT SCORED: $done20 of 20 runs are finished"; exit 1; }
    TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py|read286\.py|read293\.py|rules293\.py'
    while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
        echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir -p $S/bundles $S/run $S/logs
    made=0
    for arm in h9 h11; do
        for s in 6 7 8 9 10 11 12 13 14 15; do
            n=$(name $arm $s)
            grep -qx DONE $D/logs/$n.log 2> /dev/null || continue
            for kind in trained untrained; do
                if [ $kind = trained ]; then out=$S/bundles/$n.npz; else out=$S/bundles/$n.floor.npz; fi
                [ -f $out ] && continue
                PYTHONPATH=$D/causal/stage267:$BASE OMP_NUM_THREADS=4 $PY $D/causal/stage296/bundle296.py $D/runs/$n $out \
                    $([ $kind = untrained ] && echo --untrained) > $S/logs/bundle_${kind}_${arm}_s$s.log 2>&1 \
                    || { echo "FAILED: bundle $kind $arm s$s"; exit 1; }
                made=$((made + 1))
            done
        done
    done
    echo "$(date '+%F %T') $made bundles made; reading"
    PYTHONPATH=$BASE $PY $S/score351.py read --workers 6 > $S/logs/read.log 2>&1 || { echo "FAILED: read (see $S/logs/read.log)"; exit 1; }
    echo "$(date '+%F %T') STAGE 351 SCORED"
    ;;
*) echo "unknown step $step"; exit 1 ;;
esac
done
