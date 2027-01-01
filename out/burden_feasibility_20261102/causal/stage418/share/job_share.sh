#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
[ "$(sha256sum $D/stage418p8b/warm.py | cut -c1-12)" = f08825ef319e ] && (cd $D/adni/stage418p && sha256sum -c --quiet targets_local.npz.sha256) || { echo "JOB FAILED: another trainer or other targets"; exit 0; }
PYTHONPATH=$D/stage418p8b:$D/stage305:$D/stage90:$D:out/regional_pilot_20261028/shim:. python $D/stage418share/share418.py $D/adni/stage418p/targets_local.npz $D/adni/bank_n4_96 && echo "JOB DONE" || echo "JOB FAILED"
exit 0
