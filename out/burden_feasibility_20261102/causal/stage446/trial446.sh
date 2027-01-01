#!/bin/bash
# Every step on made-up people.   bash trial446.sh OUT [step ...]
cd "$(dirname "$0")" || exit 1
N=/data/natalia/stage446_trial; O=$1; shift; mkdir -p "$O/local"
export S434_ANY=250 S446_SIZES=${S446_SIZES:-8,1,1,10,1,2,4,10,10} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C=$(cd .. && pwd); export PYTHONPATH=$N/code/stage446:$C/stage434:$C/stage361:$C/stage322:$C/stage320:/data/natalia/stage433_trial/checkout/out/burden_feasibility_20261102/adni/stage115/vendor
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
for s in "$@"; do
    if [ $s = second ]; then $PY second446.py "$O" --adni $N/adni --anchors x --manifest x --freesurfer x --jobs ${J:-6}; else $PY parcels446.py $s "$O" --adni $N/adni --jobs ${J:-6}; fi 2>&1 | tail -8 || exit 1
done
