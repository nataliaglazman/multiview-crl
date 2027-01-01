#!/bin/bash
# Attempt 30: arm A seeds 7 and 8 first, then arm B seed 6 (coordinator, 09:32:36 GMT: they go first; B after or beside; all inside 29.5 GPU hours). Each starts when 9 GB of memory and 6 GB of the card are free.
cd "$(dirname "$0")" || exit 1
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
card_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1 / 1024)}'; }
for a in "turned 7" "turned 8" "drawn 6"; do
    until [ "$(free_gb)" -ge 9 ] && [ "$(card_gb)" -ge 6 ]; do sleep 10; done
    [ "$a" = "drawn 6" ] && [ -e hold_b ] && { echo "B is held"; break; }
    echo "$(date -u '+%F %T') GMT $a: memory free $(free_gb) GB, card $(card_gb) GB"
    bash run30.sh $a >> train30.log 2>&1 &
    sleep 120
done
wait
echo "ALL ENDED $(date -u '+%F %T')"
