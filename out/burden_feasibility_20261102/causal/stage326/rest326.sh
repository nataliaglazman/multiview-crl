#!/bin/bash
# Stage 326: the other 14 regions (140 jobs), once first326.py says that they follow, and the watcher that reads the whole stage at the end.
#   bash causal/stage326/rest326.sh s326a40
set -euo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}"   # ROOT: only for a rehearsal
TAG=${1:?usage: rest326.sh TAG}
S=out/burden_feasibility_20261102/causal/stage326
SENT=$S/logs/submit_${TAG}_rest.log
say() { echo "$(date '+%F %T') $*"; }
if [ -e $S/wait.pid ] && kill -0 "$(cat $S/wait.pid)" 2> /dev/null; then say "the first watcher still runs (PID $(cat $S/wait.pid))"; exit 1; fi
bash $S/submit326.sh $TAG rest > $SENT 2>&1 || { say "the submission stopped: $(tail -n 2 $SENT)"; exit 1; }
tail -n 1 $SENT
grep "^SUBMIT FAILED" $SENT || true
setsid nohup bash -c "$(cat $S/wait326.sh)" wait326.sh $TAG all > $S/logs/wait_${TAG}_all.log 2>&1 < /dev/null &
echo $! > $S/wait.pid
say "the watcher is started (PID $(cat $S/wait.pid), log logs/wait_${TAG}_all.log)"
