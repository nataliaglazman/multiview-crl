#!/bin/bash
# Attempt 34, seed 6: autoencoder with 512 numbers, turned up then as drawn, beside 31a's copies when 16 GB are free, else when they have ended.
cd "$(dirname "$0")" || exit 1
export YES34="29 Dec 2026 11:07:10 GMT, card: Yes, up to 38 hours"
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
for k in turned drawn; do
  until [ "$(free_gb)" -ge 16 ]; do sleep 10; done
  echo "$(date -u '+%F %T') GMT autoencoder 512 $k: memory free $(free_gb) GB"
  bash run34.sh autoencoder $k 512 6 >> train34.log 2>&1 &
  sleep 300
done
wait; echo "ALL ENDED $(date -u '+%F %T')"
