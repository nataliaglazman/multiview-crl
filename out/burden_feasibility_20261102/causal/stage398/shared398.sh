#!/bin/bash
cd "$(dirname "$0")" || exit 1
T=1; . ./env398.sh
export CUDA_VISIBLE_DEVICES=""
nice -n 19 "$PY" $S/shared398.py numbers && nice -n 19 "$PY" $S/shared398.py read
