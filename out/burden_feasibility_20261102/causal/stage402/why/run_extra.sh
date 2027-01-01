#!/usr/bin/env bash
# Waits for the frozen simulation's short versions, then runs the extra ones.
cd "$(dirname "$0")"
while kill -0 "$1" 2>/dev/null; do sleep 5; done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/ng24/miniconda3/envs/monai_env/bin/python
$py sim402b.py run sim_extra --variants pair08 people1 people2 fewer crowded24 crowded48 crowded_w1 crowded_w025 crowded_split base_split base48
$py sim402b.py run sim_extra --variants steps
