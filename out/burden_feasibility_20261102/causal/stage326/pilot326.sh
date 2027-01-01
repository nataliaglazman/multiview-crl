#!/bin/bash
# Stage 326: when the pilot's five runs at DOSE are done: writes their codes and reads the pilot's rule.
#   bash causal/stage326/pilot326.sh 40        (waits for the runner whose PID is in run_pilot.pid)
set -euo pipefail
cd /home/ng24/projects/multiview-crl
DOSE=${1:?usage: pilot326.sh 40|20|10}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
PY=$HOME/miniconda3/envs/monai_env/bin/python
while kill -0 "$(cat $S/run_pilot.pid)" 2> /dev/null; do sleep 20; done
grep -q "STAGE 326 pilot TRAINED" $S/logs/run_pilot.log || { tail -n 4 $S/logs/run_pilot.log; exit 1; }
bash $S/bundle326.sh "_s295a${DOSE}_codebatch_predict0_c10_"
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" $S/score326.py pilot "$DOSE"
date
