#!/bin/bash
# Attempt N on the lab PC, one step after the other; every step goes on where it stopped.   bash run_n.sh
H=$(cd "$(dirname "$0")/.." && pwd); . "$H/sim/env.sh"; cd "$H" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd simn && sha256sum -c --quiet frozen_n.sha256) || { echo "a frozen file changed"; exit 1; }
for step in "checks 4" "bias 6" "reads 6" "graph 6" "answer"; do
    $PY simn/simn418.py $step || { echo "STOPPED at $step"; exit 1; }
done
echo "ALL DONE"
