#!/usr/bin/env bash
# Same versions as run_extra4.sh, the long one (all five difficulties) first. Finished runs are skipped.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/ng24/miniconda3/envs/monai_env/bin/python
for s in 4010 4011 4012 4013 4014 4015; do $py sim402e.py run sim_extra --variants big_all --seeds $s; done
for s in 4010 4011 4012 4013 4014 4015; do
    $py sim402e.py run sim_extra --variants small_errors big_errors big_base big_pair big_people big_moves big_crowded --seeds $s
done
