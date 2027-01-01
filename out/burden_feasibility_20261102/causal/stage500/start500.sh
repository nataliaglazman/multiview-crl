#!/bin/bash
# Started inside a cluster job that is already up: check500.sh as it is, once.
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102; L=$D/adni/logs/stage500_check.log
[ ! -e $L ] || { echo "not started: the check has begun already"; exit 1; }
for f in $D/adni/logs/stage499*.log $D/adni/logs/stage493_score*.log; do [ -e "$f" ] && ! tail -n 1 "$f" | grep -q "JOB DONE\|JOB FAILED" && { echo "not started: $f is still being written"; exit 1; }; done
setsid nohup bash $D/stage500/check500.sh >> $L 2>&1 < /dev/null &
sleep 3; echo "started in $(hostname)"
