#!/bin/bash
# Stage 242's null and power simulation (synthetic only). Single-threaded processes at normal priority (at nice 10 they
# got about 4% of a CPU on the loaded PC); tables and worlds of the two widest codes run side by side.
cd "$(dirname "$0")/.." || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for W in 32 64 128; do
  ( $PY noise242.py table --units $W --out sim/table_$W.json > sim/log_$W.txt 2>&1 &&
    $PY noise242.py worlds --units $W --worlds 20 --out sim/worlds_$W.json >> sim/log_$W.txt 2>&1 ) &
done
for W in 512 1024; do
  $PY noise242.py table --units $W --out sim/table_$W.json > sim/log_table_$W.txt 2>&1 &
  $PY noise242.py worlds --units $W --worlds 20 --out sim/worlds_$W.json > sim/log_worlds_$W.txt 2>&1 &
done
wait
$PY noise242.py read sim --summary sim/summary.txt > sim/read.log 2>&1
echo DONE >> sim/read.log
