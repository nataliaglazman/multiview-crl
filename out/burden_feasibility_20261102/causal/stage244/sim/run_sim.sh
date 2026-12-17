#!/bin/bash
# Stage 244's simulation: eight chunks in parallel at normal priority, one thread each (synthetic only).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
for d in 5 7 10 16; do $PY noise244.py worlds --type E --dims $d --worlds 40 --out sim/worlds_E_d$d.json > sim/log_E_d$d.txt 2>&1 & done
for k in U F S H; do $PY noise244.py worlds --type $k --dims 10 16 --worlds 20 --out sim/worlds_$k.json > sim/log_$k.txt 2>&1 & done
wait
$PY noise244.py cuts sim --summary sim/cuts.txt --json sim/cuts.json > sim/log_cuts.txt 2>&1
echo "simulation done $(date +%H:%M)"
