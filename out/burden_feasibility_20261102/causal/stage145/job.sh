#!/bin/bash
# Stage 145 C inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage145/job.sh on the cluster, beside
# crop_warm.py and crop_masks.npz; rules in HANDOFF section 6, written before the runs): crop training, one 8-unit block
# per crop of stage 137, seeds side by side, each crop_warm.py through runai_warm.sh with 3 CPU threads. crop_warm.py
# imports the cluster's tracked warm.py (sha256 69506dc9..., checked) and changes nothing in it.
# runai_warm.sh leaves a run whose log has a DONE line alone and trains any other from step 0, so a restarted pod
# (Run:ai preempted stage 136's first job) repeats only the unfinished seeds.
#   bash out/burden_feasibility_20261102/stage145/job.sh SEED...
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
BANK=$D/bank_causal_nofield_fixedpos
P=ssl_crop4_restail_t104_causal_nofield_fixedpos_codebatch_c8x4_20k_a100
echo "$(date '+%F %T') stage 145 C job on $(hostname): seeds $*"
for seed in "$@"; do
    WARM=stage145/crop_warm.py THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 --seed "$seed" &
done
wait
for seed in "$@"; do echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"; done
echo "$(date '+%F %T') stage 145 C job done"
