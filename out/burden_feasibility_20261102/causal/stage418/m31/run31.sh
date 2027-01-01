#!/bin/bash
# Attempt 31a. Under Natalia's yes for attempt 26:   YES26="time" bash run31.sh SEED
. "$(dirname "$0")/../m26/env26.sh"; cd /home/ng24/projects/multiview-crl || exit 1
Q=$C/stage418/m31
[ -n "${YES26:-}" ] || { echo "Natalia's own yes is missing: nothing is trained"; exit 1; }
(cd $H && sha256sum -c --quiet frozen_26.sha256) && (cd $Q && sha256sum -c --quiet frozen_31a.sha256) || { echo "a frozen file changed"; exit 1; }
echo 500 > /proc/self/oom_score_adj; export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
B=${B31:-$D/bank_causal_nofield_fixedpos_s302a} STEPS=${STEPS31:-20000} EVERY=${EVERY31:-1250} RUNS=${RUNS31:-$D/runs} LOGS=${LOGS31:-$D/logs}
n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_still31_secondown418_nb1999_codebatch_predict0_c512_20k_s$1
[ -e $RUNS/$n ] && { echo "$n exists: look first"; exit 1; }
t=$SECONDS L=$LOGS/$n.log; echo "$(date -u '+%F %T') GMT start $n (yes: $YES26)"
$PY $Q/run31.py own $H/targets26.npz $B $RUNS/$n cold $STEPS $EVERY --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999 --jitter 2 --rotate 3 \
    --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --seed $1 --keep-checkpoints > $L 2>&1
echo "$n $((SECONDS - t)) s, $(tail -n 1 $L | cut -c1-120)" | tee -a $Q/seconds.txt
grep "second task on [0-9]* \(people outside\|training people\), step" $L
