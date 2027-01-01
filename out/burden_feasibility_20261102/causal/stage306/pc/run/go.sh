cd "$(dirname "$0")"; ROOT=$(cd ../../../../../.. && pwd)
export PYTHONPATH=$ROOT/out/burden_feasibility_20261102:$ROOT/out/regional_pilot_20261028/shim:$ROOT OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
PY=$HOME/miniconda3/envs/monai_env/bin/python
$PY make_sets.py && $PY score306.py measure 12 known_con32 ref c64_end c64_20000 && for s in known_con32 c64_end c64_20000; do $PY score306.py rule $s; echo; done; echo FINISHED
