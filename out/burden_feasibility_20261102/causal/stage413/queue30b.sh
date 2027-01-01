#!/bin/bash
# Attempt 30 arm B (its condition is met: arm A's weaker scan .547, .22 needed): starts when 9 GB of memory and 7 GB of the card are free; attempt N goes on afterwards.
cd "$(dirname "$0")" || exit 1
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
card_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1 / 1024)}'; }
until [ "$(free_gb)" -ge 9 ] && [ "$(card_gb)" -ge 7 ]; do sleep 10; done
echo "$(date -u '+%F %T') GMT drawn: memory free $(free_gb) GB, card $(card_gb) GB"
bash run30.sh drawn 6 >> train30.log 2>&1 &
sleep 120
(cd ../stage418 && setsid nohup bash simn/wait_n.sh >> simn/run3.log 2>&1 &)
wait
