#!/bin/bash
set -e
cd "$(dirname "$0")/../../../.."; D=out/burden_feasibility_20261102 C=out/burden_feasibility_20261102/causal
export PYTHONPATH=$C/stage339:$C/stage328:$C/stage331:$C/stage323:$C/stage318:$C/stage305:$C/stage304/quick:$C/stage281:$C/stage260:$C/stage251:$C/stage187:$C/stage208:$C/stage90:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 THREADS=3 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
T=$(mktemp -d /tmp/s339l.XXXX); trap 'rm -rf "$T"' EXIT
~/miniconda3/envs/monai_env/bin/python $C/stage339/trial_links339.py "$T/w"
