#!/bin/bash
# Stage 434, step 1: counts only.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage434
export CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=$D/stage434:$D/stage325:$D/stage322:$D/stage320:$D/stage263:$D/stage232:$D/stage226:$D/stage225:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
if python "$D/stage434/count434.py" "$O/counts.json" "$A" --anchors "$A/stage105/anchors.csv" --manifest "$A/bank_n4_96/manifest.csv" --freesurfer "$A/stage138/freesurfer.csv"; then echo "JOB DONE"; else echo "JOB FAILED"; fi
