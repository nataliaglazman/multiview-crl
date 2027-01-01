#!/bin/bash
# Stage 420's two training rehearsals inside one Run:ai pod without a graphics card, on made-up scans only (kept in the pod's own /tmp). Always exits 0.
cd "$(dirname "$0")/../../.." || exit 0
export ROOT=$PWD; D=out/burden_feasibility_20261102; H=$ROOT/$D/stage420
export C=$ROOT/$D PY=$(command -v python) T=6 WIDTH=$ROOT/$D/stage90/adni_width.py DET=$H/det301.py PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=''
W=/tmp/rehearse420_$$; mkdir -p $W/t/bin; echo "$(date '+%F %T') START rehearsal on $(hostname)"
(cp $DET $W/t/bin/; export REST=$C/stage305:$C/stage333:$C/stage90:$C:$ROOT/out/regional_pilot_20261028/shim:$ROOT OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PARCELS=$C/adni/stage212/parcels212.npz
 PYTHONPATH=$H:$C/stage415:$REST python $H/test420.py $W/t/work from3 > $H/rehearsal_tests.log 2>&1; echo "tests ended with $?") &
(bash $H/trialt420.sh $W/j > $H/rehearsal_job.log 2>&1; echo "job trial ended with $?") &
wait; rm -rf $W; echo "$(date '+%F %T') JOB DONE rehearsal"
