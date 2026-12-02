#!/bin/bash
# Stage 103 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage103/job.sh on the cluster; rules in
# HANDOFF.md section 6, written before submission): stage 93's control-arm seed 4 model (200,000 steps at the recipe's
# rate) continued 200,000 more steps at 1e-4, with stage 93's flags and seed, a checkpoint every 10,000, through
# runai_warm.sh with the cluster's stage93/warm.py (read-only reuse).
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k
START=${P}_plus20k_lr1e-4_a100_s4
NAME=${P}_plus20k_lr1e-4_plus200k_a100_s4
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units 8 --contrastive-loss-type infonce --predict-weight 1 --keep-checkpoints"
echo "$(date '+%F %T') stage 103 job on $(hostname): $NAME from $START"
WARM=stage93/warm.py THREADS=12 bash $D/runai_warm.sh "$NAME" $D/bank_causal_nofield_fixedpos 200000 10000 $FLAGS \
    --seed 4 --lr 1e-4 --init-run "$D/runs/$START/model.pt"
echo "$(date '+%F %T') stage 103: $(tail -1 "$D/logs/$NAME.log")"
