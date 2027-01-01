#!/bin/bash
# the reading again after a fix to how it is saved
cd "$(dirname "$0")/../../../.."; S=out/burden_feasibility_20261102/causal/stage370
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
/home/ng24/miniconda3/envs/monai_env/bin/python $S/score370.py read > $S/reread.log 2>&1 && date '+%F %T SCORED' | tee $S/SCORED
