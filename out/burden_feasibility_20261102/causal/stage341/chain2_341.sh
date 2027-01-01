#!/bin/bash
# Stage 341, step 2. Safe to start again: finished runs are skipped.
set -e
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
P=/home/ng24/miniconda3/envs/monai_env/bin/python
trap 'echo "CHAIN STOPPED $(date)"' ERR
$P step2_341.py short
$P step2_341.py long
echo "CHAIN DONE $(date)"
