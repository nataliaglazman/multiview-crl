#!/bin/bash
# Every step on made-up people.   bash trial448.sh OUT step ...
cd "$(dirname "$0")" || exit 1
N=/data/natalia/stage448_trial; O=$1; shift; mkdir -p "$O/local"
export S434_ANY=250 S448_INNER434=${S448_INNER434:-20} S446_SIZES=8,1,1,10,1,2,4,10,10 S448_SIZES=${S448_SIZES:-6,4,3,1,1,1,4,4,50} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
C=$(cd .. && pwd); X=/data/natalia/stage400_trial/read/checkout D=out/burden_feasibility_20261102
export A=$D/adni H=$C/stage406
P=$(cd "$X" && eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$C/stage406/job_read406.sh")" | tr ':' '\n' | sed "s#^out/#$X/out/#; s#^\.\$#$X#" | tr '\n' ':')
export PYTHONPATH=$C/stage448:$C/stage446:$C/stage434:$C/stage361:$C/stage322:$C/stage320:$P
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
for s in "$@"; do
    if [ $s = again ] || [ $s = why ]; then $PY ${s}448.py "$O" --adni $N/adni; else $PY inner448.py $s "$O" --adni $N/adni --jobs ${J:-4}; fi > "$O/$s.log" 2>&1 || { tail -15 "$O/$s.log"; echo "FAILED $s"; exit 1; }
    tail -2 "$O/$s.log" | cut -c1-900
done
