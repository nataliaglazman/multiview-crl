#!/bin/bash
# Attempts 33 and 34, seed 6, in the order of the rules' "room"; each starts when 16 GB are free (a network takes 5 to 6) and at most four of mine train at once.
cd "$(dirname "$0")" || exit 1
export YES34="29 Dec 2026 11:07:10 GMT, card: Yes, up to 38 hours"
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
mine() { pgrep -cf "^/home/ng24/miniconda3/envs/monai_env/bin/python .*(run26|run31).py (train|own)"; }
while read -r job; do
  until [ "$(free_gb)" -ge 16 ] && [ "$(mine)" -lt 4 ]; do sleep 10; done
  echo "$(date -u '+%F %T') GMT $job: memory free $(free_gb) GB"
  bash run34.sh $job >> train34.log 2>&1 < /dev/null &
  sleep 240
done <<J
autoencoder turned 512 6 alike
contrastive turned 128 6 alike
autoencoder turned 512 6 random
autoencoder drawn 512 6 alike
J
wait; echo "ALL ENDED $(date -u '+%F %T')"
