#!/bin/bash
# Stage 284's watcher: waits for train284.sh (its PID in causal/stage284/train.pid) to end, then runs score284.sh.
# Its own PID goes to causal/stage284/wait.pid.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage284
echo $$ > "$S/wait.pid"
pid=$(cat "$S/train.pid")
echo "$(date +%H:%M) waiting for train284.sh (PID $pid)"
while kill -0 "$pid" 2> /dev/null; do sleep 120; done
echo "$(date +%H:%M) training ended"
tail -3 "$S/logs/train.log"
bash "$S/score284.sh"
rc=$?
echo "$(date +%H:%M) watcher done (exit $rc)"
