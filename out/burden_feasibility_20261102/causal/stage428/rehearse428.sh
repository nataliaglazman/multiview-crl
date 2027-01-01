#!/bin/bash
# The training rehearsals of stages 427 and 428 inside one Run:ai pod without a graphics card, on made-up scans only (kept in the pod's own /tmp). Always exits 0.
cd "$(dirname "$0")/../../.." || exit 0
export ROOT=$PWD; D=out/burden_feasibility_20261102; H=$ROOT/$D/stage428_rehearsal
export C=$ROOT/$D PY=$(command -v python) T=6 WIDTH=$ROOT/$D/stage90/adni_width.py DET=$H/det301.py PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=''
W=/tmp/rehearse428_$$; mkdir -p $W; echo "$(date '+%F %T') START rehearsal on $(hostname)"
(bash $H/427/trialt427.sh $W/a > $H/rehearsal_427.log 2>&1; echo "427 ended with $?") &
(bash $H/428/trialt428.sh $W/b > $H/rehearsal_428.log 2>&1; echo "428 ended with $?") &
wait; rm -rf $W; echo "$(date '+%F %T') JOB DONE rehearsal"
