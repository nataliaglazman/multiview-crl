#!/bin/bash
# Stage 242 correction 1: more worlds at D = 16 (null 40, two memorisation sizes 20 each), then the pooled margins.
cd "$(dirname "$0")/.." || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for W in 32 64 128 512 1024; do
  $PY noise242.py worlds --units $W --worlds 40 --scenarios null --dims 16 --out sim/worlds_d16null_$W.json > sim/log_d16null_$W.txt 2>&1 &
  $PY noise242.py worlds --units $W --worlds 20 --scenarios phi.05k10,phi.15k10 --dims 16 --out sim/worlds_d16mem_$W.json > sim/log_d16mem_$W.txt 2>&1 &
done
wait
$PY noise242.py margins sim --summary sim/margins.txt > sim/margins.log 2>&1
$PY noise242.py read sim --summary sim/summary.txt > sim/read.log 2>&1
echo DONE >> sim/margins.log
