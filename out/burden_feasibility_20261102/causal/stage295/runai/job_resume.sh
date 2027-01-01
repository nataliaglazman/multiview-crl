#!/bin/bash
# Stage 295 inside one Run:ai A100, second version (the fourth amendment in causal/stage295/NOTES.md on the PC, 22 Dec).
# On the cluster it replaces out/burden_feasibility_20261102/stage295/job.sh by a rename; the first version stays
# there as job_v1.sh. As the first version: the frozen recipe with stage 76 B's flags on one of this stage's banks
# (LETTER: a10, a20, a40) at UNITS content units (8 or 10), the given seeds side by side with 3 CPU threads each. A
# finished run is left alone. What differs: each unfinished run trains under stage 301's copy of the trainer
# (stage301/warm.py, sha256 74919e5963e4) with --resume-every SAVE, through stage 301's run_resumable.sh. So a run
# that Run:ai stops continues from its last save when the job starts again. A run with no save is moved into
# stage295/aside/ with its log (gate G3 reads that log) and trains from step 0.
# Two ways back to the first version's run (the cluster's own trainer from step 0, through runai_warm.sh):
#   - the copy is not on the cluster, or is not the file named above: every run of this start;
#   - a run's trainer exits with an error before its first save: that run, after its folder and log are moved aside.
# The job always exits 0: a non-zero exit makes Run:ai start the pod again without a word.
#   bash out/burden_feasibility_20261102/stage295/job.sh LETTER UNITS SEED...
# S295_STEPS, S295_EVERY, S295_SAVE, S295_PAUSE and S295_THREADS shorten a test (test_job_resume.sh); no job sets them.
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
LETTER=$1 UNITS=$2
shift 2
STEPS=${S295_STEPS:-20000} EVERY=${S295_EVERY:-2000} SAVE=${S295_SAVE:-1000} PAUSE=${S295_PAUSE:-30}
THREADS=${S295_THREADS:-3}
BANK=$D/bank_causal_nofield_fixedpos_s295$LETTER
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295${LETTER}_abl_codebatch_predict1_c${UNITS}_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units $UNITS --contrastive-loss-type infonce --predict-weight 1"
ASIDE=$D/stage295/aside
COPY=$D/stage301
COPY_SHA=74919e5963e4
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "$(date '+%F %T') START stage 295 job on $(hostname) ($gpu): bank $LETTER, $UNITS units, seeds $* (job script 2: runs continue from a save)"
case "$gpu" in *A100*) ;; *) echo "FAILED: the GPU is not an A100 (gate G1)"; exit 0 ;; esac
[ -s "$BANK/READY295.json" ] || { echo "FAILED: $BANK has no READY295.json (copy_banks.sh writes it once the checksums match)"; exit 0; }
use_copy=1
have=$(sha256sum "$COPY/warm.py" 2> /dev/null | cut -c1-12)
if [ "$have" != "$COPY_SHA" ] || [ ! -f "$COPY/run_resumable.sh" ] || [ ! -f "$COPY/resume301.py" ]; then
    use_copy=0
    echo "stage 301's copy is not at $COPY (warm.py: ${have:-none}, wanted $COPY_SHA): every run trains the first version's way"
fi
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS

done_log() { grep -qaE '^DONE' "$1" 2> /dev/null; }

old_way() {  # SEED: the first version's run; runai_warm.sh removes the run folder and starts a new log
    THREADS=$THREADS bash $D/runai_warm.sh "${P}_s$1" "$BANK" "$STEPS" "$EVERY" $FLAGS --seed "$1"
}

one() {  # SEED
    local seed=$1 name=${P}_s$1 log run status tries=0 q f
    log=$D/logs/$name.log run=$D/runs/$name
    if done_log "$log"; then echo "s$seed: finished before this start"; return 0; fi
    if [ $use_copy = 0 ]; then old_way "$seed"; return; fi
    while true; do
        HEADER="$(date '+%F %T') $name on $(hostname): stage301/warm.py $BANK cold $STEPS $EVERY $FLAGS --seed $seed --resume-every $SAVE" \
            PY=python bash "$COPY/run_resumable.sh" "$log" "$run" "$ASIDE" -- \
            python "$COPY/warm.py" "$BANK" "$run" cold "$STEPS" "$EVERY" $FLAGS --seed "$seed" --resume-every "$SAVE"
        status=$?
        if done_log "$log"; then return 0; fi
        tries=$((tries + 1))
        sleep "$PAUSE"  # a pod that is being stopped ends during this pause, before anything below moves a file
        if [ $status -ge 128 ]; then
            echo "$(date '+%F %T') s$seed: the trainer was killed (status $status); left as it is for the next start"
            return 1
        fi
        if [ ! -e "$run/resume.pt" ]; then
            q=$ASIDE/${name}_failed_$(date +%m%d_%H%M%S)
            mkdir -p "$q" || return 1
            for f in "$run" "$log"; do if [ -e "$f" ]; then mv "$f" "$q/" || return 1; fi; done
            echo "$(date '+%F %T') s$seed: the copy exited with status $status before its first save; moved to $q; the cluster's trainer from step 0"
            old_way "$seed"
            return
        fi
        if [ $tries -ge 2 ]; then
            echo "$(date '+%F %T') s$seed: the trainer exited with status $status twice; left with its save for the next start"
            return 1
        fi
        echo "$(date '+%F %T') s$seed: the trainer exited with status $status; continuing once more from its save"
    done
}

for seed in "$@"; do
    one "$seed" &
done
wait
finished=0
for seed in "$@"; do
    last=$(tail -c 300 "$D/logs/${P}_s$seed.log" 2> /dev/null | tr -d '\0' | tail -1)
    echo "s$seed: $last"
    [ "$last" = DONE ] && finished=$((finished + 1))
done
echo "$(date '+%F %T') END: $finished of $# runs finished"
exit 0
