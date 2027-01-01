#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=stage476 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
umask 077
mkdir -p adni/stage483
exec >>adni/stage483/run.log 2>&1
trap 'echo "STOP line $LINENO" >&2' ERR
date -u
(cd stage483 && sha256sum --quiet -c frozen.sha256)
echo "ccf6517ac238f581f6d03a933dcb23eb8d3b838738395378fdc1fae165eb78e6  stage476/align474.py" | sha256sum --quiet -c -
python stage483/score483.py adni adni/stage483 --jobs 10
echo "DONE"
