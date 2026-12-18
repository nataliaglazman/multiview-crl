#!/bin/bash
# Stage 254's noise check on the PC (made-up data only). One file per repeat under noise/; rerun to resume.
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
$PY noise254.py run noise --jobs 8 && $PY noise254.py read noise noise254.json > noise254.txt && echo "READ"
