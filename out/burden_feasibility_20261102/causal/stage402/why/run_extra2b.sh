#!/usr/bin/env bash
# Same versions as run_extra2.sh and run_extra3.sh, the most telling first; finished runs are skipped.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/ng24/miniconda3/envs/monai_env/bin/python
until [ -f sim_extra/fix_pair_4010.json ]; do sleep 2; done
kill -TERM -- "-$1"
sleep 2
$py sim402c.py run sim_extra --variants fix_pair fix_pair_people
for s in 4010 4011 4012 4013 4014 4015; do $py sim402c.py run sim_extra --variants fix_pair_moves fix_moves fix_people --seeds $s; done
for s in 4010 4011 4012 4013 4014 4015; do $py sim402d.py run sim_extra --variants moves3_long moves15_long still_long --seeds $s; done
