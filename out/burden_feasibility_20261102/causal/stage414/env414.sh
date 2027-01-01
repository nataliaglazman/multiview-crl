cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102 || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python; export PYTHONPATH=/home/ng24/projects/multiview-crl PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
echo 700 > /proc/self/oom_score_adj
