#!/bin/bash
# Stage 340: all of spot340.py on made-up scans.
set -e
cd "$(dirname "$0")"; export PYTHONPATH=../stage330:. OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1; PY=~/miniconda3/envs/monai_env/bin/python
M=$(mktemp -d /tmp/s340.XXXX); trap 'rm -rf "$M"' EXIT
$PY mock340.py $M; for v in t1 flair; do for s in train val test; do $PY ../stage330/window330.py cut $M/stage330/boxes $M/bank_n4_192 $s $v; done; done
$PY spot340.py place $M/place.json --adni $M --procs 6; $PY spot340.py read $M/read.json --adni $M --place $M/place.json; echo TRIAL DONE
