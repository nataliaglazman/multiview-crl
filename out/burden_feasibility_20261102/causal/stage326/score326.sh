#!/bin/bash
# Stage 326's read on this PC, after all 190 runs of 50,000 steps, or 120 if the first part ruled one kind of batches out (their codes are written by long326.sh and job326.sh): the tests, the
# reader's check on stage 302's 40 known codes, every read (GPU), then the gates, the rules and the estimate.
#   bash causal/stage326/score326.sh s326a20
set -euo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}"   # ROOT: only for a rehearsal
TAG=${1:?usage: score326.sh TAG}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
PY=$HOME/miniconda3/envs/monai_env/bin/python
echo 800 > /proc/self/oom_score_adj
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
python3 $S/test_rules326.py
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
mkdir -p $S/run
[ -s $S/run/known_now.txt ] || { "$PY" $S/known326.py w wr rn rr > $S/run/known_now.part && mv $S/run/known_now.part $S/run/known_now.txt; }
echo "$(date '+%F %T') reading"
"$PY" $S/scorelong326.py reads $TAG
echo "$(date '+%F %T') the rules"
"$PY" $S/scorelong326.py verdict $TAG
echo "$(date '+%F %T') STAGE 326 READ"
