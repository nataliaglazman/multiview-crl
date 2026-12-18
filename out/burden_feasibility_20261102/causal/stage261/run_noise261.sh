#!/bin/bash
# Stage 261's full noise check on the PC (made-up boxes only; WORKERS workers, default 14; NICE, default 0). Writes noise/calibration.json,
# noise/worlds.json, noise/margins.json and noise/noise.log; refuses to start over an existing margins file.
#   bash run_noise261.sh
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
P=$PWD
for s in 257 254 249 240 187 219 223 213 212 156 90; do P=$P:$PWD/../stage$s; done  # 249 240 187 219: noise249's order
export PYTHONPATH=$P:$PWD/../..:$PWD/../../../regional_pilot_20261028/shim:$PWD/../../../..
[ -e noise/margins.json ] && { echo "noise/margins.json exists: not run again"; exit 1; }
mkdir -p noise
echo $$ > noise/run.pid
sha256sum core261.py noise261.py > noise/code.sha256
taskset -c 0-15 nice -n "${NICE:-0}" /home/ng24/miniconda3/envs/monai_env/bin/python noise261.py run noise \
    --workers "${WORKERS:-14}" > noise/noise.log 2>&1
status=$?
rm -f noise/run.pid
echo "noise261.py exited with status $status" >> noise/noise.log
exit $status
