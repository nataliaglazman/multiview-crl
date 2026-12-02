#!/bin/bash
# Stage 100 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage100/job.sh on the cluster; rules in
# HANDOFF section 6, written before the runs): AnInfoNCE at 8 units on the fixed-position bank, five seeds side by side,
# each a warm_an.py run through runai_warm.sh (WARM=warm_an.py: the tracked warm.py, sha256 69506dc9..., plus
# --anisotropic) with 3 CPU threads. The flags are stage 76 B's 8-unit recipe (the reference) plus --anisotropic.
#   bash out/burden_feasibility_20261102/stage100/job.sh SEED...
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
BANK=$D/bank_causal_nofield_fixedpos
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_aninfonce_c8_20k_a100
FLAGS="--pool tail --t1key t1_04 --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce"
FLAGS="$FLAGS --predict-weight 1 --content-units 8 --code-batches 500 --code-neighbours 31 --anisotropic"
echo "$(date '+%F %T') stage 100 job on $(hostname): seeds $*"
for seed in "$@"; do
    WARM=warm_an.py THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 $FLAGS --seed "$seed" &
done
wait
for seed in "$@"; do echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"; done
echo "$(date '+%F %T') stage 100 job done"
