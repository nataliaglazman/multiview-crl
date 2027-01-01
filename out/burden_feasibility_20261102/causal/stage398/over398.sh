#!/bin/bash
cd "$(dirname "$0")" || exit 1
T=4; . ./env398.sh
export CUDA_VISIBLE_DEVICES=""
exec nice -n 19 "$PY" $S/over398.py "$1"
