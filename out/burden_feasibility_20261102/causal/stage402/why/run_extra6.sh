#!/usr/bin/env bash
# 28 Dec 2026, 23:29 GMT: shorten the last queues, since the PC is shared. Arguments: process groups of run_extra2b.sh and run_extra5.sh.
# Kept: random moves with long training (EXTRA3.md) for all six runs, people lined up alone (EXTRA2.md) for all six, larger patches on
# lined-up pairs (EXTRA5.md) for three runs. Dropped: still_long, which equals "steps" (EXTRA.md); fix_moves and fix_pair_moves after
# their first run; the 1,500-step versions with larger patches, uninformative as EXTRA4.md says.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py=/home/ng24/miniconda3/envs/monai_env/bin/python
( until [ -f sim_extra/big_fix_pair_4012.json ]; do sleep 1; done; kill -TERM -- "-$2" ) &
until [ -f sim_extra/fix_people_4010.json ]; do sleep 1; done
kill -TERM -- "-$1"
sleep 2
for s in 4010 4011 4012 4013 4014 4015; do $py sim402d.py run sim_extra --variants moves3_long moves15_long --seeds $s; done
$py sim402c.py run sim_extra --variants fix_people
wait
