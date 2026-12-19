#!/bin/bash
# Stage 261's two checks after the stop, on the PC (made-up boxes only; WORKERS workers, default 14; NICE, default 10).
# Writes checks/check261.json and checks/check261.log; refuses to start over an existing report.
#   bash run_check261.sh
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
P=$PWD
for s in 257 254 249 240 187 219 223 213 212 156 90; do P=$P:$PWD/../stage$s; done  # 249 240 187 219: noise249's order
export PYTHONPATH=$P:$PWD/../..:$PWD/../../../regional_pilot_20261028/shim:$PWD/../../../..
[ -e checks/check261.json ] && { echo "checks/check261.json exists: not run again"; exit 1; }
mkdir -p checks
sha256sum core261.py noise261.py check261.py > checks/code.sha256
taskset -c 0-15 nice -n "${NICE:-10}" /home/ng24/miniconda3/envs/monai_env/bin/python check261.py run checks \
    --workers "${WORKERS:-14}" > checks/check261.log 2>&1
status=$?
echo "check261.py exited with status $status" >> checks/check261.log
exit $status
