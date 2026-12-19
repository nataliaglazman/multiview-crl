#!/bin/bash
# Stage 262, check R: R2's worlds (F, H, S at D 20-35, 20 worlds each) and R1's 128-unit check curve, seven processes
# at one thread each, spread over all CPUs (synthetic only).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=.:.
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
for k in F H S; do
    for dims in "20 25" "30 35"; do
        taskset -c "$CPUS" $PY recal262.py worlds "recal/worlds_${k}_${dims// /_}.json" --type $k --dims $dims \
            > "recal/log_${k}_${dims// /_}.txt" 2>&1 &
    done
done
taskset -c "$CPUS" $PY recal262.py check128 recal/check128_n393.json > recal/log_check128.txt 2>&1 &
wait
echo "check R simulations done $(date +%H:%M)"
ls recal/*.json | wc -l
