#!/bin/bash
# Stage 340, second check: again340.py on made-up scans whose FLAIR is moved by up to 1 voxel per axis against T1.
set -e
cd "$(dirname "$0")"; export PYTHONPATH=../stage330:. OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1; PY=~/miniconda3/envs/monai_env/bin/python
$PY again340.py test
M=$(mktemp -d /tmp/s340.XXXX); trap 'rm -rf "$M"' EXIT
$PY mock340b.py $M; for v in t1 flair; do for s in train val test; do $PY ../stage330/window330.py cut $M/stage330/boxes $M/bank_n4_192 $s $v; done; done
$PY spot340.py place $M/place.json --adni $M --procs 6
OMP_NUM_THREADS=1 $PY again340.py contrast $M/again_place.json --adni $M --place $M/place.json --procs 6; $PY again340.py read $M/read.json --adni $M --place $M/again_place.json; echo TRIAL DONE
