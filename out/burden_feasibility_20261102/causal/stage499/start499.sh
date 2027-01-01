#!/bin/bash
# Started inside a cluster job that is already up: stage 499 as it is, once.   start499.sh [again]
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102; L=$D/adni/logs/stage499.log
[ "${1:-}" = again ] || [ ! -e $L ] || { echo "not started: it has begun already"; exit 1; }
[ "${1:-}" != again ] || tail -n 1 $L | grep -q 'JOB FAILED' || { echo "not started again: it has not failed"; exit 1; }
setsid nohup bash $D/stage499/job499.sh >> $L 2>&1 < /dev/null &
sleep 3; echo "started in $(hostname)"
