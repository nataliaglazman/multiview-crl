#!/bin/bash
# The confirmation in new people: each part waits for 10 GB of free memory
cd "$(dirname "$0")" || exit 1; echo 800 > /proc/self/oom_score_adj; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
part() { until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 10 ]; do sleep 5; done
  echo "$(date -u '+%T') $*"; sha256sum -c --quiet frozen_fresh30.sha256 && bash ../stage418/m26/py26.sh $PWD/fresh30.py "$@" || { echo "STOPPED at $1"; exit 1; }; }
out=$(part gate); echo "$out"; grep -q "GATE PASSES" <<< "$out" || { echo "STOPPED: the gate"; exit 1; }
part draw 3; part codes; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; part read; echo "FRESH ENDED $(date -u +%T)"
