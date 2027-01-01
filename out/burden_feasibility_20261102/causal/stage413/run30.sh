#!/bin/bash
# Attempt 30 (RULES_attempt30.md): stage 413's command with one number changed, --code-neighbours 31 for 1999: batches of 32 look-alikes in place of random ones, as in stage 333's ADNI networks (both rebuild every 500 steps).
# Only with Natalia's own yes:   YES30="time of the message" bash run30.sh turned|drawn SEED
# Trainer: stage 418's m26/run26.py "none" (stage 267's trainer, scans held on the card, second task switched off).
C="$(cd "$(dirname "$0")/.." && pwd)"; . "$C/stage418/m26/env26.sh"; cd /home/ng24/projects/multiview-crl || exit 1
[ -n "${YES30:-}" ] || { echo "Natalia's own yes is missing: nothing is trained"; exit 1; }
(cd $D/causal/stage413 && sha256sum -c --quiet frozen_30_rules.sha256 frozen_30_run.sha256) && (cd $H && sha256sum -c --quiet frozen_26.sha256) || { echo "a frozen file changed"; exit 1; }
echo 500 > /proc/self/oom_score_adj; export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
case "$1" in turned) k=_quiet398 ;; drawn) k= ;; *) echo "turned or drawn"; exit 1 ;; esac
n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a${k}_alike413_nb31_codebatch_predict0_c512_20k_s$2
[ -e $D/runs/$n ] && { echo "$n exists: look first"; exit 1; }
t=$SECONDS L=$D/logs/$n.log; echo "$(date -u '+%F %T') GMT start $n (yes: $YES30)"
$PY $H/run26.py train none - $D/bank_causal_nofield_fixedpos_s302a$k $D/runs/$n cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3 \
    --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --seed $2 --keep-checkpoints > $L 2>&1
echo "$n $((SECONDS - t)) s, $(tail -n 1 $L | cut -c1-120)" | tee -a $C/stage413/seconds30.txt
