#!/bin/bash
# Stage 271 after gate G271 (19 Dec 16:48: H passes, 111 of 120; L fails, 92 of 120, so L is not read on C, P, n, m).
# Arm C with H and the described I and F, then P, Cn and Cm with H. One stage at a time on the PC.
D=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage271
R=/home/ng24/projects/multiview-crl
echo $$ > $D/logs/run_rest.pid
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$R/out/burden_feasibility_20261102:$R/out/regional_pilot_20261028/shim:$R
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
cd $D
$PY $D/run271.py C166 C167 C168 C169 C170 --methods H I F --out $D/run --jobs 12 --device cuda > $D/logs/run_C.log 2>&1 || exit 1
$PY $D/run271.py P Cn166 Cn167 Cn168 Cn169 Cn170 Cm166 Cm167 Cm168 Cm169 Cm170 --methods H --out $D/run --jobs 12 --device cuda > $D/logs/run_PnM.log 2>&1 || exit 2
echo finished > $D/logs/run_rest.done
