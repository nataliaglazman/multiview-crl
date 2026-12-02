#!/bin/bash
# Stage 93 inside one Run:ai A100 (copied with warm.py to out/burden_feasibility_20261102/stage93/ on the cluster; rules
# in HANDOFF.md section 6): stage 86b's final (180,000-step) seed 4 model continued 20,000 more steps at three learning
# rates side by side, with stage 86b's flags and seed, through runai_warm.sh with stage93/warm.py and 5 CPU threads each.
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units 8 --contrastive-loss-type infonce --predict-weight 1 --keep-checkpoints"
echo "$(date '+%F %T') stage 93 job on $(hostname)"
for lr in 1e-4 3e-4 1e-3; do
    WARM=stage93/warm.py THREADS=5 bash $D/runai_warm.sh "${P}_plus20k_lr${lr}_a100_s4" $D/bank_causal_nofield_fixedpos \
        20000 5000 $FLAGS --seed 4 --lr "$lr" --init-run "$D/runs/${P}_a100_s4/model.pt" &
done
wait
for lr in 1e-4 3e-4 1e-3; do echo "lr $lr: $(tail -1 "$D/logs/${P}_plus20k_lr${lr}_a100_s4.log")"; done
