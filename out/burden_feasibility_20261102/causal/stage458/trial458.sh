#!/bin/bash
# Every step on made-up people.   bash trial458.sh OUT step ...
cd "$(dirname "$0")" || exit 1
N=/data/natalia/stage458_trial; O=$1; shift; mkdir -p "$O/local" "$N"
if [ ! -e $N/adni ]; then mkdir $N/adni; for f in /data/natalia/stage456_trial/adni/*; do ln -s "$(readlink -f "$f")" $N/adni/$(basename "$f"); done; ln -s /data/natalia/stage456_trial/o $N/adni/stage456; fi
export S434_ANY=250 S446_SIZES=8,1,1,10,1,2,4,10,10 S458_SIZES=${S458_SIZES:-4,8,2,4,4,4} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
C=$(cd .. && pwd); export PYTHONPATH=$C/stage458:$C/stage456:$C/stage452:$C/stage446:$C/stage434:$C/stage361:$C/stage322:$C/stage320:/data/natalia/stage433_trial/checkout/out/burden_feasibility_20261102/adni/stage115/vendor
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
for s in "$@"; do if [ "$s" = test ]; then $PY test_hard458.py "$O" $N/adni; else $PY hard458.py $s "$O" --adni $N/adni --jobs ${J:-6}; fi 2>&1 | tail -${T:-6} | cut -c1-1200; done
