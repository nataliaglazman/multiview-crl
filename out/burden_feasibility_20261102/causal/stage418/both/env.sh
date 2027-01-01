cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage418 || exit 1
C=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal; PY=/home/ng24/miniconda3/envs/monai_env/bin/python
P=$C/stage418/both:$C/stage418; for s in 409 406 400 384 376 371 375 344 339 328 331 323 318 317 305; do P=$P:$C/stage$s; done
export PYTHONPATH=$P:$C/stage304/quick:$C/stage281:$C/stage260:$C/stage251:$C/stage187:$C/stage208:$C/stage90:$C/stage355:$C/stage345:$C/stage343:$C/stage340:$C/stage330:$C/stage410:$C/..:/home/ng24/projects/multiview-crl
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=
echo 700 > /proc/self/oom_score_adj
