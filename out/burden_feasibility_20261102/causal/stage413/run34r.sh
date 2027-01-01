#!/bin/bash
# Rule 18: YES34="..." bash run34r.sh 512|128        goes on from the last good step; halves the rate after a jump, twice at most
C="$(cd "$(dirname "$0")/.." && pwd)"; . "$C/stage418/m26/env26.sh"; cd /home/ng24/projects/multiview-crl || exit 1
[ -n "${YES34:-}" ] || { echo "Natalia's own yes is missing: nothing is trained"; exit 1; }
W=$1; case "$W" in 512) at=22000 ;; 128) at=16000 ;; *) echo "512 or 128"; exit 1 ;; esac
(cd $D/causal/stage413 && sha256sum -c --quiet frozen_34d.sha256) && (cd $H && sha256sum -c --quiet frozen_26.sha256) || { echo "a frozen file changed"; exit 1; }
echo 500 > /proc/self/oom_score_adj; export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
head=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_rebuild413 tail=_nb1999_codebatch_predict0_c${W}
from=$D/runs/${head}1e3still${tail}_60k_s6; path=$C/stage413/path34r_$W.txt
grep -a "held-out reconstruction loss" $D/logs/$(basename $from).log | awk -v m=$at '$2 > 0 && $2 <= m {print $2, $NF, "first"}' > $path
rate=3e-4
for try in 1 2 3; do
  n=${head}go${try}still${tail}_from${at}_s6; L=$D/logs/$n.log
  [ -e $D/runs/$n ] && { echo "$n exists: look first"; exit 1; }
  ck=$from/model_$(printf %05d $((at - ${base:-0}))).pt; [ -s "$ck" ] || { echo "no $ck"; exit 1; }
  t=$SECONDS; echo "$(date -u '+%F %T') GMT start $n rate $rate from $at (yes: $YES34)"
  $PY $C/stage413/run34r.py $rate $ck $D/bank_causal_nofield_fixedpos_s302a_quiet398 $D/runs/$n cold $((60000 - at)) 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999 --jitter 0 --rotate 0 \
    --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units $W --seed 6 --keep-checkpoints --recon-only > $L 2>&1 &
  p=$! seen=0 why="ran to its end"
  while kill -0 $p 2>/dev/null; do sleep 10
    m=$(grep -a "held-out reconstruction loss" $L 2>/dev/null | tail -n 1 | awk '{print $2, $NF}'); [ -n "$m" ] || continue
    s=${m% *} e=${m#* }
    if [ $s -eq 0 ]; then
      [ $seen = 0 ] && { seen=first; tail -n 1 $path | awk -v e=$e '{exit !(e > .99 * $2 && e < 1.01 * $2)}' || { kill $p; echo "A CHECK FAILS: error $e at the start against $(tail -n 1 $path)"; exit 1; }; }
      continue; fi
    [ "$s" = "$seen" ] && continue; seen=$s; now=$((at + s))
    r=$(awk -v s=$now -v e=$e 'NR == 1 || $2 < b {b = $2} {q[$1] = $2} END {n = (e < b) ? e : b; if (e > 1.05 * b) print "JUMP"; else if ((s - 10000) in q && e > .98 * q[s - 10000] && e <= 1.02 * n) print "END"; else print "ON"}' $path)
    if [ "$r" = JUMP ]; then echo "$now $e broken" >> $path.broken; sleep 15; kill $p; why="JUMP at $now"; break; fi
    echo "$now $e $n" >> $path
    [ "$r" = END ] && { sleep 15; kill $p; why="error fell by less than 2% over 10,000 steps"; break; }
  done; wait $p 2>/dev/null
  echo "$n $((SECONDS - t)) s, $why, $(tail -n 1 $path)" | tee -a $C/stage413/seconds34.txt
  case "$why" in JUMP*) ;; *) exit 0 ;; esac
  last=$(tail -n 1 $path); g=${last##* }
  [ "$g" = "$n" ] && { base=$at; at=${last%% *}; from=$D/runs/$n; }
  rate=$(awk -v r=$rate 'BEGIN {print r / 2}')
done
echo "three jumps: stopped"
