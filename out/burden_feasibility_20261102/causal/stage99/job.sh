#!/bin/bash
# Stage 99 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage99/job.sh on the cluster; rules in
# HANDOFF.md section 6): stage 85's acb arm (main bank, code batches) at WIDTH units, the seeds side by side, each a
# warm.py run through runai_warm.sh with the checkout's tracked warm.py and 3 CPU threads (five runs share the job's
# 16 cores).
#   bash out/burden_feasibility_20261102/stage99/job.sh 16|24|32 SEED...
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
R=ssl_uni_jitter_nopatch_restail_t104_causal_nofield
FLAGS="--pool tail --t1key t1_04 --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce"
FLAGS="$FLAGS --predict-weight 1"
W=$1
shift
case $W in
    16 | 24 | 32) ;;
    *)
        echo "width $W is not one of stage 99's (16, 24, 32)"
        exit 1
        ;;
esac
BANK=$D/bank_causal_nofield_fixedpos
P=${R}_fixedpos_abl_codebatch_predict1_c${W}_20k_a100
FLAGS="$FLAGS --content-units $W --code-batches 500 --code-neighbours 31"
echo "$(date '+%F %T') stage 99 job on $(hostname): width $W, seeds $*"
for seed in "$@"; do
    THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 $FLAGS --seed "$seed" &
done
wait
for seed in "$@"; do echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"; done
