#!/bin/bash
# Check S16 (rules in HANDOFF section 5, written 7 Dec before its code ran; the user's OK 7 Dec about 22:15, "okay
# let's try s16"). First the replica (batch 32 on S6's fixed training set must reproduce S6's ordinary_w10_s0; no run
# otherwise), then one batch-2,048 run timed alone, then the 30 runs and the 12 floors (6 jobs x 2 threads), then the
# report into s16_report.txt. CPU only, nice 10; never beside a report audit.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date +%H:%M) S16 replica"
nice -n 10 "$PY" resolution_sim.py replica --threads 2 || { echo "$(date +%H:%M) replica failed: no run"; exit 1; }
echo "$(date +%H:%M) one batch-2,048 run, timed alone"
nice -n 10 "$PY" resolution_sim.py run s16/batch2048_s0.4_seed0.json --arm batch2048 --scale 0.4 --seed 0 --threads 2
echo "$(date +%H:%M) the grid"
nice -n 10 "$PY" resolution_sim.py grid s16 --jobs 6 --threads 2
"$PY" resolution_sim.py report s16 > s16_report.txt
cat s16_report.txt
echo "$(date +%H:%M) S16 done"
