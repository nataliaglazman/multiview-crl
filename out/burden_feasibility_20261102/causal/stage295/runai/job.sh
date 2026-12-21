#!/bin/bash
# Stage 295 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage295/job.sh on the cluster; rules in
# causal/stage295/NOTES.md on the PC): the frozen recipe with stage 76 B's flags on one of this stage's banks (LETTER:
# a10, a20, a40) at UNITS content units (8 or 10), the given seeds side by side, each a warm.py run through
# runai_warm.sh with the checkout's tracked warm.py and 3 CPU threads (five runs share the job's 16 cores), as stage
# 279's job.sbatch ran them on CREATE. Only the bank differs from the recipe. A finished run is left alone, so a job
# the scheduler stops and starts again repeats only its unfinished runs. The job always exits 0: a non-zero exit
# makes Run:ai start the pod again without a word.
#   bash out/burden_feasibility_20261102/stage295/job.sh LETTER UNITS SEED...
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
LETTER=$1 UNITS=$2
shift 2
BANK=$D/bank_causal_nofield_fixedpos_s295$LETTER
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295${LETTER}_abl_codebatch_predict1_c${UNITS}_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units $UNITS --contrastive-loss-type infonce --predict-weight 1"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "$(date '+%F %T') START stage 295 job on $(hostname) ($gpu): bank $LETTER, $UNITS units, seeds $*"
case "$gpu" in *A100*) ;; *) echo "FAILED: the GPU is not an A100 (gate G1)"; exit 0 ;; esac
[ -s "$BANK/READY295.json" ] || { echo "FAILED: $BANK has no READY295.json (copy_banks.sh writes it once the checksums match)"; exit 0; }
for seed in "$@"; do
    if grep -qaE '^DONE' "$D/logs/${P}_s$seed.log" 2> /dev/null; then echo "s$seed: finished before this start"; fi
    THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 $FLAGS --seed "$seed" &
done
wait
finished=0
for seed in "$@"; do
    last=$(tail -c 300 "$D/logs/${P}_s$seed.log" | tr -d '\0' | tail -1)
    echo "s$seed: $last"
    [ "$last" = DONE ] && finished=$((finished + 1))
done
echo "$(date '+%F %T') END: $finished of $# runs finished"
exit 0
