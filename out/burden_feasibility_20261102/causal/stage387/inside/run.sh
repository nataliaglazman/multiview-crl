#!/bin/bash
cd "$(dirname "$0")"; sha256sum -c --quiet frozen.sha256 || { echo STOPPED; exit 1; }
echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
PY=/home/ng24/miniconda3/envs/monai_env/bin/python; mkdir -p out
$PY inside387.py run out/part1.csv pixels ALL-11 > run1.log 2>&1 & a=$!
$PY inside387.py run out/part2.csv untrained rebuild > run2.log 2>&1 & b=$!
wait $a || echo "STOPPED 1"; wait $b || echo "STOPPED 2"
(cat out/part1.csv; tail -n +2 out/part2.csv) > out/networks.csv; $PY inside387.py result out/networks.csv > out/result_first.txt; echo "$(date +%T) FIRST DONE"
$PY inside387.py run out/part3.csv FOUR-11 > run3.log 2>&1 & a=$!
$PY inside387.py run out/part4.csv FOUR-7 > run4.log 2>&1 & b=$!
wait $a || echo "STOPPED 3"; wait $b || echo "STOPPED 4"
(cat out/part1.csv; for i in 2 3 4; do tail -n +2 out/part$i.csv; done) > out/networks.csv; $PY inside387.py result out/networks.csv > out/result.txt; echo "$(date +%T) ALL DONE"
