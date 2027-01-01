#!/bin/bash
# Stage 421's training rehearsal inside one Run:ai pod without a graphics card, on made-up scans only (kept in the pod's own /tmp). Always exits 0.
cd "$(dirname "$0")/../../.." || exit 0
export ROOT=$PWD; D=out/burden_feasibility_20261102; H=$ROOT/$D/stage421_rehearsal
export C=$ROOT/$D PY=$(command -v python) T=12 WIDTH=$ROOT/$D/stage90/adni_width.py DET=$H/det301.py PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=''
W=/tmp/rehearse421_$$; mkdir -p $W; echo "$(date '+%F %T') START rehearsal on $(hostname)"
(bash $H/trialt421.sh $W/j > $H/rehearsal_job.log 2>&1; echo "job trial ended with $?") &
wait; rm -rf $W; echo "$(date '+%F %T') JOB DONE rehearsal"
