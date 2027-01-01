#!/bin/bash
# Attempts 33 and 34 (RULES_attempt33.md, RULES_attempt34.md): attempt 30's command with another width and, for the autoencoder, --recon-only.
#   YES34="time of Natalia's message" bash run34.sh contrastive|autoencoder turned|drawn 512|128 SEED alike|random
C="$(cd "$(dirname "$0")/.." && pwd)"; . "$C/stage418/m26/env26.sh"; cd /home/ng24/projects/multiview-crl || exit 1
[ -n "${YES34:-}" ] || { echo "Natalia's own yes is missing: nothing is trained"; exit 1; }
(cd $D/causal/stage413 && sha256sum -c --quiet frozen_34.sha256) && (cd $H && sha256sum -c --quiet frozen_26.sha256) || { echo "a frozen file changed"; exit 1; }
echo 500 > /proc/self/oom_score_adj; export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
case "$1" in contrastive) w=alike413 more= ;; autoencoder) w=rebuild413 more=--recon-only ;; *) echo "contrastive or autoencoder"; exit 1 ;; esac
case "$2" in turned) k=_quiet398 ;; drawn) k= ;; *) echo "turned or drawn"; exit 1 ;; esac
case "$5" in alike) nb=31 ;; random) nb=1999 ;; *) echo "alike or random"; exit 1 ;; esac
case "$3" in 512|128) ;; *) echo "512 or 128"; exit 1 ;; esac
n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a${k}_${w}_nb${nb}_codebatch_predict0_c$3_20k_s$4
[ -e $D/runs/$n ] && { echo "$n exists: look first"; exit 1; }
t=$SECONDS L=$D/logs/$n.log; echo "$(date -u '+%F %T') GMT start $n (yes: $YES34)"
$PY $H/run26.py train none - $D/bank_causal_nofield_fixedpos_s302a$k $D/runs/$n cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours $nb --jitter 2 --rotate 3 \
    --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units $3 --seed $4 --keep-checkpoints $more > $L 2>&1
echo "$n $((SECONDS - t)) s, $(tail -n 1 $L | cut -c1-120)" | tee -a $C/stage413/seconds34.txt
