#!/bin/bash
# Stage 326's long runs on this PC (NOTES.md, "The training length changed", 23 Dec 12:05; the user: "Train longer"). E's network
# for 50,000 steps with stage 301's copy of the trainer. It saves its whole state every 1,000 steps, so a run that stops goes on
# from there. Started from memory (bash -c with this text), as the leader of its own process group; its PID goes to long_MODE.pid.
#   pilot TAG   five whole-brain runs, 11 units, look-alike batches (31 neighbours), seeds 16-20
#   whole TAG   the test's 30 whole-brain runs: 11 and 128 units, look-alike and random (1999) batches, seeds 6-15 and 6-10
# The card and the memory are shared: at most $(cat slots) runs at once, each starts only with 7 GB of memory and 4.5 GB of the card
# free, and these runs are the first the system stops if memory runs out. After a run its codes are written (codes326.py): steps
# 10,000 to 50,000 and the untrained network. The networks go to /data, with a link to each finished run in runs/.
#   DRY=1 ... prints the commands and does nothing else.   ROOT, S326_STEPS, S326_EVERY, S326_SAVE, S326_SEEDS: only for tests.
set -uo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}" || exit 1
D=out/burden_feasibility_20261102
S=$D/causal/stage326
export PY=$HOME/miniconda3/envs/monai_env/bin/python
WARM=$D/causal/stage301/warm.py
RUNS=${RUNS:-/data/natalia/synthetic_banks/stage326/runs}
B=$D/bank_causal_nofield_fixedpos
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
STEPS=${S326_STEPS:-50000} EVERY=${S326_EVERY:-2000} SAVE=${S326_SAVE:-1000}
CODES=${S326_CODES:-10000 20000 30000 40000 50000}
mode=${1:?usage: long326.sh pilot|whole TAG} tag=${2:?usage: long326.sh pilot|whole TAG}
case $tag in s326a20 | s326a10 | s326a40) ;; *) echo "unknown bank $tag"; exit 1 ;; esac
jobs=()   # BANK UNITS NEIGHBOURS SEED
case $mode in
    pilot) for s in ${S326_SEEDS:-16 17 18 19 20}; do jobs+=("$tag 11 31 $s"); done ;;
    whole)
        for nb in 31 1999; do for s in 6 7 8 9 10; do jobs+=("$tag 11 $nb $s"); done; done
        for nb in 31 1999; do for s in 11 12 13 14 15; do jobs+=("$tag 11 $nb $s"); done; done
        for nb in 31 1999; do for s in 6 7 8 9 10; do jobs+=("$tag 128 $nb $s"); done; done ;;
    *) echo "unknown mode $mode"; exit 1 ;;
esac
while read -r want file; do
    [ "$(sha256sum "$D/causal/$file" | cut -c1-12)" = "$want" ] || { echo "$file is not $want"; exit 1; }
done <<< "74919e5963e4 stage301/warm.py
66e1cef73170 stage301/run_resumable.sh
da1d4f253b04 stage301/resume301.py
cee2a4d38d02 stage267/warm.py
5d61926d4a48 stage277/bundle277.py"
name() { # BANK UNITS NEIGHBOURS SEED
    local r=
    [ "$3" = 1999 ] && r=_nb1999
    echo "${P}_$1${r}_codebatch_predict0_c$2_50k_s$4"
}
done_run() { grep -qax DONE "$D/logs/$1.log" 2> /dev/null && [ -s "$RUNS/$1/report.json" ]; }
memory() { awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
card() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1; }
train() { # BANK UNITS NEIGHBOURS SEED
    local n cmd
    n=$(name "$@")
    cmd=("$PY" "$WARM" "${B}_$1" "$RUNS/$n" cold "$STEPS" "$EVERY" --pool tail --t1key t1_04 --backbone ae --cut-residual
        --code-batches 500 --code-neighbours "$3" --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
        --predict-weight 0 --content-units "$2" --seed "$4" --keep-checkpoints --resume-every "$SAVE")
    if [ "${DRY:-0}" = 1 ]; then echo "${cmd[*]}"; return; fi
    if [ -e "$D/logs/$n.log" ] && ! head -n 1 "$D/logs/$n.log" | grep -qa "stage 326"; then echo "$n.log is not this stage's"; return 1; fi
    HEADER="$(date '+%F %T') $n on $(hostname) ($gpu): stage 326 $mode, stage 301's warm.py 74919e5963e4, ${cmd[*]:1}" \
        PYTHONPATH=$D:out/regional_pilot_20261028/shim:. bash $D/causal/stage301/run_resumable.sh "$D/logs/$n.log" "$RUNS/$n" "$RUNS/aside" -- "${cmd[@]}"
    if ! done_run "$n"; then echo "$(date '+%F %T') STOPPED $n: $(tail -n 1 "$D/logs/$n.log" | tr '\r' ' ' | cut -c1-160)"; return 1; fi
    [ -e "$D/runs/$n" ] || ln -s "$RUNS/$n" "$D/runs/$n"
    PYTHONPATH=$D/causal/stage267:$D:out/regional_pilot_20261028/shim:. PYTHONWARNINGS=ignore "$PY" $S/codes326.py "$RUNS/$n" $S/bundles $CODES > "$S/logs/codes_$n.log" 2>&1 \
        || { echo "$(date '+%F %T') NO CODES $n: $(tail -n 1 "$S/logs/codes_$n.log" | cut -c1-160)"; return 1; }
    echo "$(date '+%F %T') done $n"
}
if [ "${DRY:-0}" = 1 ]; then for j in "${jobs[@]}"; do train $j; done; exit 0; fi
echo 800 > /proc/self/oom_score_adj
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
# Every batch of scans needs about 100 MB for a moment. By default each run hands that memory back and asks for it again at every step,
# which takes most of the step when the PC is short of memory; with these two settings it keeps it (measured 23 Dec, 16:41).
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
mkdir -p "$RUNS" "$S/bundles" "$S/logs"
bank=${B}_$tag
for f in train_t1_04 train_flair test_t1_04 test_flair train_zc test_zc; do [ -s "$bank/$f.npy" ] || { echo "$bank lacks $f.npy"; exit 1; }; done
echo "$(date '+%F %T') stage 326 $mode: ${#jobs[@]} runs of $STEPS steps on $bank, on $(hostname) ($gpu)"
finished() { done_run "$1" && [ -s "$S/bundles/$1.floor.npz" ] && [ -s "$S/bundles/$1.s$(printf %05d "${CODES##* }").npz" ]; }
for attempt in 1 2 3; do
    for j in "${jobs[@]}"; do
        n=$(name $j)
        if finished "$n"; then [ $attempt = 1 ] && echo "skip $n (done)"; continue; fi
        while [ "$(jobs -rp | wc -l)" -ge "$(cat $S/slots)" ] || [ "$(memory)" -lt 7 ] || [ "$(card)" -lt 4500 ]; do sleep 15; done
        echo "$(date '+%F %T') start $n (attempt $attempt; ${#jobs[@]} runs in all; memory $(memory) GB, card $(card) MiB free)"
        train $j &
        sleep "${S326_GAP:-25}"
    done
    wait
done
missing=0
for j in "${jobs[@]}"; do n=$(name $j); finished "$n" || { echo "NOT FINISHED: $n"; missing=1; }; done
[ $missing = 0 ] || { echo "$(date '+%F %T') STAGE 326 $mode FAILED"; exit 1; }
echo "$(date '+%F %T') STAGE 326 $mode TRAINED"
