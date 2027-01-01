cd "$(dirname "$0")"; sha256sum -c --quiet frozen3.sha256 || { echo STOPPED; exit 1; }
echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
go() { ONLY=$2 $PY inside387.py run out/w_$1.csv $3 > w_$1.log 2>&1 || echo "STOPPED $1"; }
go f1 disc FOUR-11 & go f2 stripes FOUR-11 & go f3 disc FOUR-7 & go f4 stripes FOUR-7 & wait
nice $PY cuts.py > cuts.txt; echo "$(date +%T) FOUR DONE"
