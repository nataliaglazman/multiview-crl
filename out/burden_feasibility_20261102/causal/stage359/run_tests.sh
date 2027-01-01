#!/bin/bash
# Stage 359's tests on this PC, made-up people only.   bash run_tests.sh [test names]
cd "$(dirname "$0")"
P=$(cd .. && pwd) STUDY=$(cd ../.. && pwd) ROOT=$(cd ../../../.. && pwd)
export PYTHONPATH=$P/stage359:$P/stage357:$P/stage262:$P/stage244:$P/stage347:$P/stage328:$P/stage323:$P/stage318:$P/stage305:$P/stage304/quick:$P/stage281:$P/stage260:$P/stage251:$P/stage187:$P/stage208:$P/stage90:$STUDY:$ROOT/out/regional_pilot_20261028/shim:$ROOT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
nice -n 10 "$HOME/miniconda3/envs/monai_env/bin/python" -m unittest -b ${@:-test_score359}
