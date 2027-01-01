#!/bin/bash
# rule 15 (c), (d), (e). Each program starts at 16 GB free memory, 5.5 GB free on the card and fewer than four of mine training; nothing starts after 18:30 GMT.
cd "$(dirname "$0")" || exit 1
export YES34="29 Dec 2026 11:07:10 GMT, card: Yes, up to 38 hours"
mine() { pgrep -cf "^/home/ng24/miniconda3/envs/monai_env/bin/python .*(run26.py train|run31.py own|run34s.py)"; }
room() { until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 16 ] && [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 5500 ] && [ "$(mine)" -lt 4 ]; do sleep 5; done
  [ "$(date -u +%H%M)" -lt 1830 ] || { echo "too late: $*"; exit 1; }; echo "$(date -u '+%F %T') GMT $*" | tee -a queue34.log; }
until pgrep -f "bash run34.sh contrastive turned 128 8 alike" > /dev/null || grep -q ENDED queue34b.log; do sleep 5; done; sleep 60
room autoencoder turned 128 6 alike; bash run34.sh autoencoder turned 128 6 alike >> train34.log 2>&1 < /dev/null & sleep 90
for w in 512 128; do for r in 3e-4 1e-3; do for m in moved still; do room trial $r $m $w; bash run34s.sh $r $m $w 6 3000 >> train34.log 2>&1 < /dev/null & sleep 75; done; done; done
H=../../logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_rebuild413
for w in 512 128; do
  until [ "$(for q in 3e4moved 3e4still 1e3moved 1e3still; do tail -c 20 ${H}${q}_nb1999_codebatch_predict0_c${w}_3k_s6.log 2>/dev/null; done | grep -c DONE)" = 4 ]; do sleep 5; done
  best=$(for r in 3e-4 1e-3; do for m in moved still; do echo "$(grep -a "^step  3000 held-out reconstruction loss" ${H}${r/-/}${m}_nb1999_codebatch_predict0_c${w}_3k_s6.log | awk '{print $NF}') $r $m"; done; done | sort -g | tee -a trials34.txt | awk 'NF == 3' | head -n 1 | cut -d' ' -f2-)
  [ -n "$best" ] || { echo "no recipe for $w"; continue; }
  room long $best $w; echo "recipe for $w: $best" | tee -a trials34.txt; bash run34s.sh $best $w 6 60000 >> train34.log 2>&1 < /dev/null & sleep 60
done
for s in 7 8; do for j in "drawn 512" "turned 128"; do room autoencoder $j $s alike; bash run34.sh autoencoder $j $s alike >> train34.log 2>&1 < /dev/null & sleep 90; done; done
wait; echo "QUEUE34C ENDED $(date -u +%T)"
