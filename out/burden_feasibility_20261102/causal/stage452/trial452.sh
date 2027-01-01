#!/bin/bash
# Every step on made-up people.   bash trial452.sh OUT step ...
cd "$(dirname "$0")" || exit 1
N=/data/natalia/stage452_trial; O=$1; shift; mkdir -p "$O/local" "$N"
if [ ! -e $N/adni ]; then mkdir $N/adni; for f in /data/natalia/stage446_trial/adni/*; do ln -s "$(readlink -f "$f")" $N/adni/$(basename "$f"); done; ln -s /data/natalia/stage446_trial/o4 $N/adni/stage446; fi
export S434_ANY=250 S446_SIZES=8,1,1,10,1,2,4,10,10 S452_SIZES=${S452_SIZES:-1,3,24,40,8} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C=$(cd .. && pwd); export PYTHONPATH=$C/stage452:$C/stage446:$C/stage434:$C/stage361:$C/stage322:$C/stage320:/data/natalia/stage433_trial/checkout/out/burden_feasibility_20261102/adni/stage115/vendor
for s in "$@"; do /home/ng24/miniconda3/envs/monai_env/bin/python shared452.py $s "$O" --adni $N/adni --jobs ${J:-6} 2>&1 | tail -12 | cut -c1-900; done
