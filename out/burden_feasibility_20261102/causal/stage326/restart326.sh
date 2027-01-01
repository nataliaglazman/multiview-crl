#!/bin/bash
# Stage 326: stops this PC's long runs and starts them again from their last saves (every 1,000 steps) with long326.sh as it is now.
#   bash causal/stage326/restart326.sh pilot|whole TAG
# It stops only the process group of the runner whose PID is in long_MODE.pid, after checking that it is this stage's runner.
set -euo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}"   # ROOT: only for a rehearsal
MODE=${1:?usage: restart326.sh pilot|whole TAG} TAG=${2:?usage: restart326.sh pilot|whole TAG}
S=out/burden_feasibility_20261102/causal/stage326
LOG=$S/logs/long_${MODE}_${TAG#s326}.log
[ -s $LOG ] || { echo "no log $LOG: nothing to restart"; exit 1; }
bash -n $S/long326.sh
pid=$(cat $S/long_$MODE.pid)
if kill -0 "$pid" 2> /dev/null; then
    tr '\0' ' ' < /proc/$pid/cmdline | grep -q "long326.sh $MODE $TAG" || { echo "PID $pid is not this stage's runner"; exit 1; }
    [ "$(ps -o pgid= -p "$pid" | tr -d ' ')" = "$pid" ] || { echo "PID $pid does not lead its process group"; exit 1; }
    kill -TERM -- "-$pid"
    for i in $(seq 60); do pgrep -g "$pid" > /dev/null || break; sleep 1; done
    if pgrep -g "$pid" > /dev/null; then echo "some of its programs have not ended:"; pgrep -g "$pid" -a | cut -c1-120; exit 1; fi
fi
echo "$(date '+%F %T') stopped and started again from the last saves (restart326.sh)" >> $LOG
setsid nohup bash -c "$(cat $S/long326.sh)" long326.sh "$MODE" "$TAG" >> $LOG 2>&1 < /dev/null &
echo $! > $S/long_$MODE.pid
sleep 5
kill -0 "$(cat $S/long_$MODE.pid)" || { tail -n 3 $LOG; exit 1; }
echo "$(date '+%F %T') started again (PID $(cat $S/long_$MODE.pid))"
