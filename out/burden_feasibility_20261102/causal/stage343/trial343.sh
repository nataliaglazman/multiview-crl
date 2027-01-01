#!/bin/bash
# Stage 343: all of spots343.py and recount343.py on stage 340's made-up scans.
set -e
cd "$(dirname "$0")"; export PYTHONPATH=.:../stage340:../stage330 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6; PY=~/miniconda3/envs/monai_env/bin/python
$PY spots343.py test
M=$(mktemp -d /tmp/s343.XXXX); trap 'rm -rf "$M"' EXIT
$PY ../stage340/mock340.py $M; for v in t1 flair; do for s in train val test; do $PY ../stage330/window330.py cut $M/stage330/boxes $M/bank_n4_192 $s $v; done; done
echo '{"t1": [0, 0.5, 0], "flair": [0, 0.9, 0], "lesions_per_person": [5, 6, 6]}' > $M/lesions.json
OMP_NUM_THREADS=1 $PY spots343.py place $M/place.json --adni $M --lesions $M/lesions.json --procs 6
$PY spots343.py read $M/read.json --adni $M --place $M/place.json
OMP_NUM_THREADS=1 $PY recount343.py $M/place.json $M/read.json --adni $M --procs 6; echo TRIAL DONE
