#!/bin/bash
# Stage 250, step 2, inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage250/ on the cluster; rules in
# causal/stage250/NOTES.md): the frozen recipe at 8 units on 20,000 training subjects, five seeds side by side, each the
# tracked warm.py (sha256 69506dc9...) through runai_warm.sh with 3 CPU threads, as in stages 97 and 110. The flags are
# stage 76 B's (the reference); only the bank differs. It refuses a bank whose gates have not passed.
#   bash out/burden_feasibility_20261102/stage250/job.sh SEED...
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
BANK=$D/bank_causal_nofield_fixedpos_n20k
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units 8 --contrastive-loss-type infonce --predict-weight 1"
echo "$(date '+%F %T') stage 250 job on $(hostname): seeds $*"
[ -s "$BANK/READY.json" ] || { echo "stage 250 job FAILED: $BANK has no READY.json"; exit 0; }
for seed in "$@"; do
    THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 $FLAGS --seed "$seed" &
done
wait
for seed in "$@"; do echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"; done
echo "$(date '+%F %T') stage 250 job done"
