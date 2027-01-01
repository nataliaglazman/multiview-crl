cd ~/projects/multiview-crl
D=out/burden_feasibility_20261102; K=$D/causal
export PYTHONPATH=$K/stage346:$K/stage338:$K/stage336:$K/stage304/quick:$K/stage281:$K/stage260:$K/stage251:$K/stage187:$K/stage208:$D:out/regional_pilot_20261028/shim:.
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
PY=~/miniconda3/envs/monai_env/bin/python
