#!/bin/bash
# Stage 326's runs on this PC (rules: causal/stage326/NOTES.md, written 23 Dec 09:33 before anything was built). The user's
# OK: "Run it all", 23 Dec 09:41. Run detached from memory (bash -c with this text); its PID goes to run_MODE.pid.
#   pilot [DOSE]: five whole-brain runs, 10 units, 31 neighbours, seeds 16-20, on stage 295's bank a DOSE (40, then 20).
#   whole BANK_SUFFIX: the test's 30 whole-brain runs on the stage's bank: 11 units and 128 units, 31 neighbours and random
#                 batches (1999), seeds 6-15 and 6-10.
# E's network, stage 277's E10 command but for the bank, the width, the seed, the neighbours and --keep-checkpoints.
# The card is shared with another session's runs. So: at most $(cat causal/stage326/slots) of these runs at once (the file is
# read before every start), a run starts only with 7 GB of memory and 4.5 GB of the card free, and if memory runs out these
# runs are the first that the system stops. A run that does not finish is run once more, from step 0. The networks go to
# /data (the home disk is nearly full) with a link to each finished run in runs/.
#   DRY=1 ... prints the commands and does nothing else.
set -uo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}" || exit 1
D=out/burden_feasibility_20261102
S=$D/causal/stage326
PY=$HOME/miniconda3/envs/monai_env/bin/python
WARM=$D/causal/stage267/warm.py
RUNS=/data/natalia/synthetic_banks/stage326/runs
B=$D/bank_causal_nofield_fixedpos
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
mode=${1:?usage: run326.sh pilot [40|20] | whole BANK_SUFFIX}
jobs=()
case $mode in
    pilot)
        dose=${2:-40}
        case $dose in 40 | 20) ;; *) echo "unknown dose $dose"; exit 1 ;; esac
        for s in 16 17 18 19 20; do jobs+=("s295a$dose 10 31 $s"); done ;;
    whole)
        new=${2:?the bank suffix, s326a40 or s326a20}
        case $new in s326a40 | s326a20) ;; *) echo "unknown bank $new"; exit 1 ;; esac
        for s in 6 7 8 9 10; do for nb in 31 1999; do jobs+=("$new 11 $nb $s"); done; done
        for s in 6 7 8 9 10; do for nb in 31 1999; do jobs+=("$new 128 $nb $s"); done; done
        for s in 11 12 13 14 15; do for nb in 31 1999; do jobs+=("$new 11 $nb $s"); done; done ;;
    *) echo "unknown mode $mode"; exit 1 ;;
esac
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
name() { # BANK UNITS NEIGHBOURS SEED
    local r=
    [ "$3" = 1999 ] && r=_nb1999
    echo "${P}_$1${r}_codebatch_predict0_c$2_20k_s$4"
}
done_run() { grep -qax DONE "$D/logs/$1.log" 2> /dev/null && [ -s "$RUNS/$1/report.json" ]; }
memory() { awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
card() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1; }
train() { # BANK UNITS NEIGHBOURS SEED
    local n cmd
    n=$(name "$@")
    cmd=("$PY" "$WARM" "${B}_$1" "$RUNS/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual
        --code-batches 500 --code-neighbours "$3" --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
        --predict-weight 0 --content-units "$2" --seed "$4" --keep-checkpoints)
    if [ "${DRY:-0}" = 1 ]; then echo "${cmd[*]}"; return; fi
    if [ -e "$D/logs/$n.log" ] && ! head -n 1 "$D/logs/$n.log" | grep -qa "stage 326"; then echo "$n.log is not this stage's"; return 1; fi
    rm -rf "${RUNS:?}/$n"
    { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 326 $mode, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } > "$D/logs/$n.log" 2>&1
    if done_run "$n"; then
        [ -e "$D/runs/$n" ] || ln -s "$RUNS/$n" "$D/runs/$n"
        echo "$(date '+%F %T') done $n"
    else
        echo "$(date '+%F %T') STOPPED $n: $(tail -n 1 "$D/logs/$n.log" | tr '\r' ' ' | cut -c1-160)"
    fi
}
if [ "${DRY:-0}" = 1 ]; then for j in "${jobs[@]}"; do train $j; done; exit 0; fi
echo 800 > /proc/self/oom_score_adj
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
mkdir -p "$RUNS"
bank=${B}_$(cut -d' ' -f1 <<< "${jobs[0]}")
for f in train_t1_04 train_flair test_t1_04 test_flair train_zc test_zc; do [ -s "$bank/$f.npy" ] || { echo "$bank lacks $f.npy"; exit 1; }; done
echo "$(date '+%F %T') stage 326 $mode: ${#jobs[@]} runs on $bank, on $(hostname) ($gpu)"
for attempt in 1 2; do
    for j in "${jobs[@]}"; do
        n=$(name $j)
        if done_run "$n"; then [ $attempt = 1 ] && echo "skip $n (done)"; continue; fi
        while [ "$(jobs -rp | wc -l)" -ge "$(cat $S/slots)" ] || [ "$(memory)" -lt 7 ] || [ "$(card)" -lt 4500 ]; do sleep 15; done
        echo "$(date '+%F %T') start $n (attempt $attempt; ${#jobs[@]} runs in all; memory $(memory) GB, card $(card) MiB free)"
        train $j &
        sleep 25
    done
    wait
done
missing=0
for j in "${jobs[@]}"; do n=$(name $j); done_run "$n" || { echo "NOT FINISHED: $n"; missing=1; }; done
[ $missing = 0 ] || { echo "$(date '+%F %T') STAGE 326 $mode FAILED"; exit 1; }
echo "$(date '+%F %T') STAGE 326 $mode TRAINED"
