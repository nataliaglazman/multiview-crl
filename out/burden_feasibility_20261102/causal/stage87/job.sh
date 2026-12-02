#!/bin/bash
# Stage 87 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage87/job.sh on the cluster; rules in
# HANDOFF.md section 6): the frozen recipe on the sections bank at the given width, seeds side by side, each through
# runai_warm.sh with the checkout's tracked warm.py and 3 CPU threads.
#   bash out/burden_feasibility_20261102/stage87/job.sh UNITS SEED...
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
UNITS=$1
shift
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1_c${UNITS}_20k_a100
FLAGS="--pool tail --t1key t1_04 --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce"
FLAGS="$FLAGS --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units $UNITS"
echo "$(date '+%F %T') stage 87 job on $(hostname): $UNITS units, seeds $*"
for seed in "$@"; do
    THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" $D/bank_causal_nofield_sections4 20000 2000 $FLAGS --seed "$seed" &
done
wait
for seed in "$@"; do echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"; done
