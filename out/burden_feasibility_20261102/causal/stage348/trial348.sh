#!/bin/bash
# Stage 348's trial on made-up data, on this PC.   bash trial348.sh > trial348.log 2>&1
set -e
cd "$(dirname "$0")/../../../.."; D=out/burden_feasibility_20261102 C=out/burden_feasibility_20261102/causal
export PYTHONPATH=$C/stage348:$C/stage222:$C/stage339:$C/stage328:$C/stage331:$C/stage323:$C/stage318:$C/stage305:$C/stage304/quick:$C/stage281:$C/stage260:$C/stage251:$C/stage187:$C/stage208:$C/stage90:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 THREADS=6 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
T=$(mktemp -d "${TMPDIR:-/tmp}/s348.XXXX"); trap 'rm -rf "$T"' EXIT
/home/ng24/miniconda3/envs/monai_env/bin/python $C/stage348/trial348.py "$T"
