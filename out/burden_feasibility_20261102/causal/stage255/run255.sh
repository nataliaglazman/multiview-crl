#!/bin/bash
# Stage 255 on the PC (rules in causal/stage255/NOTES.md): the fast tests, check P's calibration pilot (A_none alone,
# draws 100 on) and check P itself. Simulated data only; nothing from ADNI.
#   bash out/burden_feasibility_20261102/causal/stage255/run255.sh tests
#   bash out/burden_feasibility_20261102/causal/stage255/run255.sh pilot [--draws N] [--set k=v ...]
#   bash out/burden_feasibility_20261102/causal/stage255/run255.sh checkp
# WORKERS (default 4) sets the pool size; each worker runs one BLAS thread, pinned to CPUs 0-15.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
R=$(pwd)
D=$R/out/burden_feasibility_20261102
S=$D/causal/stage255
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$S:$D/causal/stage240:$D/causal/stage187:$D:$R/out/regional_pilot_20261028/shim:$R
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
mkdir -p "$S/sim"
cd "$S"
phase=${1:?tests, pilot or checkp}
shift
case $phase in
    tests) OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 taskset -c 0-15 "$PY" -m unittest -v test_score255 \
               > "$S/test_score255.log" 2>&1 && tail -3 "$S/test_score255.log" ;;
    pilot) taskset -c 0-15 "$PY" test_score255.py --pilot --workers "${WORKERS:-4}" "$@" ;;
    checkp) [ -e "$S/sim/checkp.json" ] && { echo "sim/checkp.json exists: check P has run"; exit 1; }
            taskset -c 0-15 "$PY" test_score255.py --check-p --workers "${WORKERS:-4}" "$@" ;;
    *) echo "unknown phase $phase"; exit 1 ;;
esac
