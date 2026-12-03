#!/bin/bash
# Stage 111 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage111/job.sh on the cluster; rules in
# HANDOFF section 6, written before the runs): check S10's Euclidean loss at 8 units on the fixed-position bank, five
# seeds side by side, each warm_euc.py (the tracked warm.py, sha256 69506dc9..., plus --euclidean; copied beside it)
# through runai_warm.sh with 3 CPU threads.
#   ARM e: stage 76 B's 8-unit recipe (code batches, prediction term) plus --euclidean 0.2;
#   ARM p: stage 110's plain flags (uniform batches, no prediction term) plus --euclidean 0.2.
#   bash out/burden_feasibility_20261102/stage111/job.sh e|p SEED...
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
BANK=$D/bank_causal_nofield_fixedpos
ARM=$1
shift
case "$ARM" in
    e)
        P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_euc_c8_20k_a100
        FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3"
        FLAGS="$FLAGS --patch-weight 0 --content-units 8 --contrastive-loss-type infonce --predict-weight 1"
        ;;
    p)
        P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_euc_c8_20k_a100
        FLAGS="--pool tail --t1key t1_04 --uniform --residual --jitter 2 --rotate 3 --patch-weight 0 --content-units 8"
        FLAGS="$FLAGS --contrastive-loss-type infonce"
        ;;
    *)
        echo "the arm must be e or p"
        exit 1
        ;;
esac
FLAGS="$FLAGS --euclidean 0.2"
echo "$(date '+%F %T') stage 111 job, arm $ARM, on $(hostname): seeds $*"
for seed in "$@"; do
    WARM=warm_euc.py THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 $FLAGS --seed "$seed" &
done
wait
for seed in "$@"; do echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"; done
echo "$(date '+%F %T') stage 111 job, arm $ARM, done"
