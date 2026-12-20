#!/bin/bash
# Stage 277's watcher: waits for train277.sh (its PID in causal/stage277/train.pid) to end, then runs score277.sh.
# Its own PID goes to causal/stage277/wait.pid.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage277
echo $$ > "$S/wait.pid"
pid=$(cat "$S/train.pid")
echo "$(date +%H:%M) waiting for train277.sh (PID $pid)"
while kill -0 "$pid" 2> /dev/null; do sleep 120; done
echo "$(date +%H:%M) training ended"
tail -3 "$S/logs/train.log"
bash "$S/score277.sh"
echo "$(date +%H:%M) watcher done (exit $?)"
