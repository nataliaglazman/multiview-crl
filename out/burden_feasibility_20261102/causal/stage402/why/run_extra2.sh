#!/usr/bin/env bash
cd "$(dirname "$0")"
while kill -0 "$1" 2>/dev/null; do sleep 5; done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for s in 4010 4011 4012 4013 4014 4015; do
    /home/ng24/miniconda3/envs/monai_env/bin/python sim402c.py run sim_extra --variants fix_pair_people fix_pair fix_pair_moves fix_moves fix_people --seeds $s
done
