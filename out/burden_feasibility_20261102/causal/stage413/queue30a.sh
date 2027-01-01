#!/bin/bash
# Attempt 30, seed 6: A when fewer than two of attempt 26's networks are left (or memory allows), then B the same way.   YES30=... bash queue30.sh
cd "$(dirname "$0")" || exit 1
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
card_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1 / 1024)}'; }
left() { pgrep -fc "^/home/ng24/miniconda3/envs/monai_env/bin/python .*run26.py train"; }
for a in turned; do   # B is held: RULES_attempt30.md, change of order
    until [ "$(free_gb)" -ge 9 ] && [ "$(card_gb)" -ge 7 ] && [ "$(left)" -lt 3 ]; do sleep 10; done
    echo "$(date -u '+%F %T') GMT $a: memory free $(free_gb) GB, card $(card_gb) GB, other networks of mine $(left)"
    bash run30.sh $a 6 >> train30.log 2>&1 &
    sleep 90   # its memory is taken by then
done
wait
