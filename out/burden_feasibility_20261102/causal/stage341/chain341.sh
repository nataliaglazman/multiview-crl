#!/bin/bash
# Stage 341, all of step 1. Safe to start again: finished runs are skipped.
set -e
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
P=/home/ng24/miniconda3/envs/monai_env/bin/python
trap 'echo "CHAIN STOPPED $(date)"' ERR
$P run341.py pilot
$P pilot341.py
$P go341.py
$P run341.py test
$P read341.py more
CUDA_VISIBLE_DEVICES="" nice -n 10 $P cost341.py run 7
echo "CHAIN DONE $(date)"
