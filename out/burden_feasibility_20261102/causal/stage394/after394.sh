#!/bin/bash
# Stage 394: once the training has ended well, the codes and the reading. Runs detached; log after.log
cd "$(dirname "$0")" || exit 1
until grep -q "TRAINED" run.log; do sleep 30; pgrep -f "run394.sh first" > /dev/null || { sleep 5; grep -q TRAINED run.log || { echo "AFTER FAILED: the training stopped"; exit 1; }; }; done
grep -q "TRAINED: 5" run.log || { echo "AFTER FAILED: $(tail -n 1 run.log)"; exit 1; }
T=4; . ./env394.sh
$PY $S/score394.py bundles > $S/bundles.log 2>&1 || { echo "AFTER FAILED: bundles"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY $S/score394.py read --workers 6 > $S/read.log 2>&1 || { echo "AFTER FAILED: read"; exit 1; }
echo "$(date '+%F %T') AFTER DONE"
