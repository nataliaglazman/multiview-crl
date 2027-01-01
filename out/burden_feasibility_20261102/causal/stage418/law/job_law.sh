#!/bin/bash
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python $D/stage418law/law418.py adni $D/adni $D/stage418law/adni.json && echo "JOB DONE" || echo "JOB FAILED"
exit 0
