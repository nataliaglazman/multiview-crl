#!/bin/bash
# Stage 433, for the figures: links433.py on the saved readings (processor only).
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102; export A=$D/adni H=$D/stage433
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
eval "$(grep '^export PYTHONPATH' "$H/job433.sh")"
if (cd "$H" && sha256sum -c --quiet frozen.sha256) && python "$H/links433.py" "$A/stage433" "$A/stage433/figures_links.json"; then echo "JOB DONE"; else echo "JOB FAILED"; fi
