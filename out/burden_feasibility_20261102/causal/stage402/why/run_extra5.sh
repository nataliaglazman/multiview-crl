#!/usr/bin/env bash
# After sim402e.py's six long runs: sim402f.py, then what is left of sim402e.py's short versions.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/ng24/miniconda3/envs/monai_env/bin/python
until [ -f sim_extra/big_all_4015.json ]; do sleep 5; done
kill -TERM -- "-$1"
sleep 2
$py sim402f.py run sim_extra --variants big_fix_pair
for s in 4010 4011 4012 4013 4014 4015; do
    $py sim402e.py run sim_extra --variants big_base big_pair big_people big_moves big_crowded small_errors big_errors --seeds $s
done
