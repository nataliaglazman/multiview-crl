#!/bin/bash
# Stage 110 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage110/job.sh on the cluster; rules in
# HANDOFF section 6, written before the runs): plain InfoNCE at 8 units on the fixed-position bank, five seeds side by
# side, each the tracked warm.py (sha256 69506dc9...) through runai_warm.sh with 3 CPU threads. The flags are stage 76
# B's 8-unit recipe (the reference) with --uniform in place of the code batches and no prediction term.
#   bash out/burden_feasibility_20261102/stage110/job.sh SEED...
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
BANK=$D/bank_causal_nofield_fixedpos
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_c8_20k_a100
FLAGS="--pool tail --t1key t1_04 --uniform --residual --jitter 2 --rotate 3 --patch-weight 0 --content-units 8"
FLAGS="$FLAGS --contrastive-loss-type infonce"
echo "$(date '+%F %T') stage 110 job on $(hostname): seeds $*"
for seed in "$@"; do
    THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 $FLAGS --seed "$seed" &
done
wait
for seed in "$@"; do echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"; done
echo "$(date '+%F %T') stage 110 job done"
