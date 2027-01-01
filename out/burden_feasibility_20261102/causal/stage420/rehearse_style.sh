#!/bin/bash
# Stage 420: the changed-scans program on the saved networks of stages 333, 344 and 415, seed 42 only, on the processor, into its own folder. Always exits 0.
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni; H=$D/stage420
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 CUDA_VISIBLE_DEVICES='' PYTHONPATH=$H:$D/stage384:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p $A/stage420_rehearse_style
python -c "
import sys, style420 as S
S.SEEDS=(42,); S.KINDS={k:v for k,v in S.KINDS.items() if k in 'sqm'}
sys.argv=['style420.py','--adni','$A','--out','$A/stage420_rehearse_style','--limit','6000']
S.main()" 2>&1 | tail -n 20
echo "$(date '+%F %T') JOB DONE rehearsal of the changed scans"
