cd "$(dirname "$0")"; echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
ONLY=stripes $PY inside387.py run out/w_s2.csv rebuild > w_s2.log 2>&1 & ONLY=disc $PY inside387.py run out/w_d2.csv rebuild > w_d2.log 2>&1 & wait; echo "$(date +%T) REBUILD DONE"
