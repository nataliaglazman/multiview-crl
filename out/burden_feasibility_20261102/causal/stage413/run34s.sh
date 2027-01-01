#!/bin/bash
# Rule 13: YES34="..." bash run34s.sh 3e-4|1e-3 moved|still 512|128 SEED STEPS     random people, turned-up scans; ends early when the error fell by less than 2% over 10,000 steps
C="$(cd "$(dirname "$0")/.." && pwd)"; . "$C/stage418/m26/env26.sh"; cd /home/ng24/projects/multiview-crl || exit 1
[ -n "${YES34:-}" ] || { echo "Natalia's own yes is missing: nothing is trained"; exit 1; }
(cd $D/causal/stage413 && sha256sum -c --quiet frozen_34b.sha256) && (cd $H && sha256sum -c --quiet frozen_26.sha256) || { echo "a frozen file changed"; exit 1; }
echo 500 > /proc/self/oom_score_adj; export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
case "$1" in 3e-4|1e-3) ;; *) echo "3e-4 or 1e-3"; exit 1 ;; esac
case "$2" in moved) move="--jitter 2 --rotate 3" ;; still) move="--jitter 0 --rotate 0" ;; *) echo "moved or still"; exit 1 ;; esac
case "$3" in 512|128) ;; *) echo "512 or 128"; exit 1 ;; esac
[ "$5" -le 60000 ] || { echo "at most 60,000 steps"; exit 1; }
every=2000; [ "$5" -le 3000 ] && every=1000
n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_rebuild413${1/-/}$2_nb1999_codebatch_predict0_c$3_$(($5 / 1000))k_s$4
[ -e $D/runs/$n ] && { echo "$n exists: look first"; exit 1; }
t=$SECONDS L=$D/logs/$n.log; echo "$(date -u '+%F %T') GMT start $n (yes: $YES34)"
$PY $C/stage413/run34s.py $1 $D/bank_causal_nofield_fixedpos_s302a_quiet398 $D/runs/$n cold $5 $every --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999 $move \
    --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units $3 --seed $4 --keep-checkpoints --recon-only > $L 2>&1 &
p=$!; why="ran to its end"
while kill -0 $p 2>/dev/null; do sleep 10
  [ "$5" -gt 10000 ] && grep -a "held-out reconstruction loss" $L | awk '{e[$2]=$NF; s=$2} END {exit !(s >= 12000 && (s-10000) in e && e[s] > .98 * e[s-10000])}' && { sleep 15; kill $p; why="error fell by less than 2% over 10,000 steps"; }
done
echo "$n $((SECONDS - t)) s, $why, $(grep -a 'held-out reconstruction loss' $L | tail -n 1)" | tee -a $C/stage413/seconds34.txt
