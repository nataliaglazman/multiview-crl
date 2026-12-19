#!/bin/bash
# The CREATE version of stage 259's job.sh (19 Dec; the user: "can you run the synthetic dataset on the create cluster
# instead"). It is job.sh with two additions, both before a block that is not finished yet starts:
# - a stop file (stage259/stop_sSEED or stage259/stop_all) ends that seed's chain after its current block;
# - with END_EPOCH set (the SLURM job's time limit), a block is not started when fewer than BLOCK_SECONDS (default
#   7 hours) are left, so the time limit never cuts a block.
# Nothing else differs: the same wrapper, trainer copy, flags, seeds and names. What follows is job.sh's own text.
# Stage 259 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage259/ on the cluster; rules in
# causal/stage259/NOTES.md): stage 250's 8-unit codes trained on, on the 20,000 subjects, in nine blocks of 20,000 steps,
# to 200,000. Five seeds side by side with 3 CPU threads each, as in stage 250.
# - Each block is the frozen recipe with stage 250's flags, through runai_warm.sh with this stage's trainer copy
#   (stage259/warm.py: the tracked warm.py plus --carry-state), started from the block before. Block b of seed s runs
#   with --seed s + 1000 b.
# - A finished block (its log has the line DONE) is skipped, so a job that Run:ai moves loses one block at most.
# - A seed whose block does not finish stops there; the other seeds go on. The job always ends with exit 0, because
#   Run:ai starts a failed pod again without saying so.
#   bash out/burden_feasibility_20261102/stage259/job.sh SEED...
# STEPS, EVERY, BLOCKS and BANK are for the stand-in test only; with other STEPS the run names end in _standin.
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
BANK=${BANK:-$D/bank_causal_nofield_fixedpos_n20k}
STEPS=${STEPS:-20000} EVERY=${EVERY:-2000} BLOCKS=${BLOCKS:-9}
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units 8 --contrastive-loss-type infonce --predict-weight 1"
finished() { grep -qax DONE "$D/logs/$1.log" 2> /dev/null; }
block_name() { # BLOCK SEED: the block that ends at 20,000 (BLOCK + 1) steps
    local tail=""
    [ "$STEPS" = 20000 ] || tail=_standin
    printf '%s_to%03dk_s%s%s' "$P" $((20 * ($1 + 1))) "$2" "$tail"
}
chain() {
    local seed=$1 from="${P}_s$1" b name
    if ! finished "$from" || [ ! -s "$D/runs/$from/model.pt" ]; then
        echo "$(date '+%F %T') s$seed: FAILED, stage 250's run is not finished here ($from)"
        return
    fi
    for b in $(seq 1 "$BLOCKS"); do
        name=$(block_name "$b" "$seed")
        if ! finished "$name"; then
            if [ -e "$D/stage259/stop_s$seed" ] || [ -e "$D/stage259/stop_all" ]; then
                echo "$(date '+%F %T') s$seed: stopped before block $b (stop file)"
                return
            fi
            if [ -n "${END_EPOCH:-}" ] && [ $(($(date +%s) + ${BLOCK_SECONDS:-25200})) -gt "$END_EPOCH" ]; then
                echo "$(date '+%F %T') s$seed: block $b not started, too little of the job's time is left"
                return
            fi
        fi
        WARM=stage259/warm.py THREADS=3 bash $D/runai_warm.sh "$name" "$BANK" "$STEPS" "$EVERY" $FLAGS \
            --seed $((seed + 1000 * b)) --init-run "$D/runs/$from/model.pt" --carry-state
        if ! finished "$name"; then
            echo "$(date '+%F %T') s$seed: FAILED in block $b: $(tail -c 300 "$D/logs/$name.log" | tr -d '\0' | tail -1)"
            return
        fi
        echo "$(date '+%F %T') s$seed: block $b of $BLOCKS is done"
        from=$name
    done
}
echo "$(date '+%F %T') stage 259 job on $(hostname): seeds $*"
[ -s "$BANK/READY.json" ] || { echo "stage 259 job FAILED: $BANK has no READY.json"; exit 0; }
cmp -s "$D/stage259/reference/flags.txt" "$D/reference/flags.txt" \
    || { echo "stage 259 job FAILED: stage259/reference is not the recipe's reference folder"; exit 0; }
for seed in "$@"; do
    chain "$seed" &
done
wait
left=0
for seed in "$@"; do
    finished "$(block_name "$BLOCKS" "$seed")" || left=$((left + 1))
done
echo "$(date '+%F %T') stage 259 job ended: $(($# - left)) of $# seeds reached the last block"
exit 0
