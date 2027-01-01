# sourced: the paths and threads of stage 302's scripts, from the repository root
cd /home/ng24/projects/multiview-crl || exit 1
D=out/burden_feasibility_20261102 S=out/burden_feasibility_20261102/causal/stage399 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D/causal/stage267:$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${T:-6} OPENBLAS_NUM_THREADS=${T:-6} MKL_NUM_THREADS=${T:-6}
