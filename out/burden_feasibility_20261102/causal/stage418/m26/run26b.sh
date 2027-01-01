#!/bin/bash
# Attempt 26, corrected numbers (AMENDMENT_26b.md). Only with Natalia's own yes:   YES26="time of the message" bash run26b.sh own|other SEED
# Stops the network if the task's error over the first 50 steps is above 2 for a scan type.
. "$(dirname "$0")/env26.sh"; cd /home/ng24/projects/multiview-crl || exit 1
[ -n "${YES26:-}" ] || { echo "Natalia's own yes is missing: nothing is trained"; exit 1; }
(cd $H && sha256sum -c --quiet frozen_26.sha256 && sha256sum -c --quiet frozen_26b.sha256 && sha256sum -c --quiet frozen_26b_run.sha256) || { echo "a frozen file changed"; exit 1; }
echo 500 > /proc/self/oom_score_adj; export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
B=$D/bank_causal_nofield_fixedpos_s302a
n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_moved26b_second${1}418_nb1999_codebatch_predict0_c512_20k_s$2
[ -e $D/runs/$n ] && { echo "$n exists: look first"; exit 1; }
t=$SECONDS L=$D/logs/$n.log; echo "$(date -u '+%F %T') GMT start $n (yes: $YES26)"
$PY $H/run26.py train $1 $H/targets26b.npz $B $D/runs/$n cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999 --jitter 2 --rotate 3 \
    --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --seed $2 --keep-checkpoints > $L 2>&1 &
p=$!
until grep -q "^parts of small" $L 2> /dev/null || ! kill -0 $p 2> /dev/null; do sleep 2; done
first=$(grep -m1 "^parts of small" $L); echo "first 50 steps: $first"
awk '{exit !(NF == 10 && $8 <= 2 && $10 <= 2)}' <<< "$first" || { kill $p; echo "STOPPED: above 2, or not read"; }
wait $p
echo "$n $((SECONDS - t)) s, $(tail -n 1 $L | cut -c1-120)" | tee -a $H/seconds.txt
