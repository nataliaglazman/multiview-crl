#!/bin/bash
# both tests of stage 425, one after the other, on made-up data. usage: run_tests.sh SCORE_FOLDER EXPORT_FOLDER
C=$(cd "$(dirname "$0")/.." && pwd); . "$C/stage425/env425.sh"; PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONUNBUFFERED=1
S425_STUDIES=8 "$PY" "$C/stage425/test_score425.py" "$1" > "$1.log" 2>&1 & 
PYTHONPATH=$EXPORTPATH CUDA_VISIBLE_DEVICES='' "$PY" "$C/stage425/test_export425.py" "$2" > "$2.log" 2>&1
wait
