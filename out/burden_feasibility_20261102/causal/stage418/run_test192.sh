#!/bin/bash
H=$(cd "$(dirname "$0")" && pwd) C=$(dirname "$0")/..; C=$(cd "$C" && pwd); export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=$H$(ls -d $C/stage{409,406,400,384,376,371,375,344,339,328,331,323,318,317,305,304/quick,281,260,251,187,208,90,355,345,343,340,330,410} 2>/dev/null | sed 's/^/:/' | tr -d '\n'):$C/..:$C/../../regional_pilot_20261028/shim:/home/ng24/projects/multiview-crl nice /home/ng24/miniconda3/envs/monai_env/bin/python "$H/${1:-test_detail192.py}"
