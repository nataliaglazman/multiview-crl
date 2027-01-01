#!/bin/bash
# rule 15 (a): contrastive with 128 numbers, seeds 7 and 8
cd "$(dirname "$0")" || exit 1
export YES34="29 Dec 2026 11:07:10 GMT, card: Yes, up to 38 hours"
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
for s in 7 8; do
  until [ "$(free_gb)" -ge 16 ]; do sleep 5; done
  echo "$(date -u '+%F %T') GMT contrastive turned 128 $s alike: memory free $(free_gb) GB" | tee -a queue34.log
  bash run34.sh contrastive turned 128 $s alike >> train34.log 2>&1 < /dev/null &
  sleep 120
done
wait; echo "QUEUE34B ENDED $(date -u +%T)"
