#!/bin/bash
# Attempt 30 after 09:52 GMT, when the PC ran out of memory: seed 8 (crashed at step 2,000 at 09:52) again from its start; arm B only when seed 7 has ended and 12 GB are free, so that others' runs have room.
cd "$(dirname "$0")" || exit 1
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
until [ "$(free_gb)" -ge 10 ]; do sleep 10; done
echo "$(date -u '+%F %T') GMT turned 8 again: memory free $(free_gb) GB"
YES30="29 Dec 2026 07:47:59 GMT, card" bash run30.sh turned 8 >> train30.log 2>&1 &
until ! kill -0 2647134 2>/dev/null; do sleep 10; done
echo "$(date -u '+%F %T') GMT seed 7 ended"
until [ "$(free_gb)" -ge 12 ] || [ -e hold_b ]; do sleep 10; done
if [ -e hold_b ]; then echo "B is held"; else
echo "$(date -u '+%F %T') GMT drawn 6: memory free $(free_gb) GB"
YES30="29 Dec 2026 07:47:59 GMT, card" bash run30.sh drawn 6 >> train30.log 2>&1 & fi
wait
echo "ALL ENDED $(date -u '+%F %T')"
