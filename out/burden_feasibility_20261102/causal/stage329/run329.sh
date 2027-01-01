#!/bin/bash
# Stage 329 on this PC, saved codes only, no GPU.   bash run329.sh test NAME | run [PROCS] | check
set -euo pipefail
cd "$(dirname "$0")"
P=$(cd .. && pwd) STUDY=$(cd ../.. && pwd) ROOT=$(cd ../../../.. && pwd) PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$P/stage329:$P/stage323:$P/stage318:$P/stage305:$P/stage304/quick:$P/stage281:$P/stage260:$P/stage251:$P/stage187:$P/stage208:$P/stage90:$STUDY:$ROOT/out/regional_pilot_20261028/shim:$ROOT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
case "${1:-}" in
test) nice -n 10 "$PY" -m unittest -b "${@:2}" ;;  # all: test_gentle329; one: test_gentle329.Words
run)
    [ ! -e result.json ] || { echo "result.json exists"; exit 1; }
    nice -n 10 "$PY" gentle329.py measure result.json "${2:-4}" > run.log 2>&1 && "$PY" gentle329.py rule result.json --out rule.txt ;;
check) nice -n 10 "$PY" check329.py result.json ;;
*) echo "test, run or check"; exit 1 ;;
esac
