# the order in which programs are found on the lab PC (source it; $C is the causal folder): part A's, as on the cluster, with the folders that part B needs behind them
source "$C/stage481/env481.sh"
export PYTHONPATH=$C/stage492:$C/stage487:$C/stage486:$PYTHONPATH:$C/stage431/third:$C/stage425:$C/stage460
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
