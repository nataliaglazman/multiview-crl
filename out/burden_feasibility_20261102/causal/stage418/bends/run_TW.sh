#!/bin/bash
# part T after the readings of copies 7 and 8; part W after part U. Each waits for free memory.
cd "$(dirname "$0")" || exit 1; echo 700 > /proc/self/oom_score_adj
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
card() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
until [ -s ../m31/read31a_8.txt ] && [ "$(free_gb)" -ge 18 ] && [ "$(card)" -ge 7000 ]; do sleep 10; done
sha256sum -c --quiet frozen_T.sha256 && echo "$(date -u +%T) T" && bash ../m26/py26.sh "$PWD/inbatch_T.py" && echo "T ENDED $(date -u +%T)"
until grep -q "U ENDED" run_U.log && [ "$(free_gb)" -ge 14 ]; do sleep 20; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet frozen_W.sha256 && echo "$(date -u +%T) W" && nice -n 5 bash ../m26/py26.sh "$PWD/inside_W.py" && echo "W ENDED $(date -u +%T)"
