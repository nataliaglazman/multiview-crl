#!/bin/bash
# Stage 86b inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage86b/job.sh on the cluster; rules in
# HANDOFF.md section 6): stage 86's seed 4 continued 60,000 more steps from its final (120,000-step) model, with stage
# 86's flags and seed, through runai_warm.sh (the checkout's tracked warm.py) with 8 CPU threads.
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units 8 --contrastive-loss-type infonce --predict-weight 1 --keep-checkpoints"
echo "$(date '+%F %T') stage 86b job on $(hostname)"
THREADS=8 bash $D/runai_warm.sh "${P}_plus40k_plus60k_plus60k_a100_s4" $D/bank_causal_nofield_fixedpos 60000 10000 \
    $FLAGS --seed 4 --init-run "$D/runs/${P}_plus40k_plus60k_a100_s4/model.pt"
echo "s4: $(tail -1 "$D/logs/${P}_plus40k_plus60k_plus60k_a100_s4.log")"
