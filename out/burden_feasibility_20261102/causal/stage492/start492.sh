#!/bin/bash
# Started inside a cluster job that is already up: one part of stage 492 as it is, once.   start492.sh a | b
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102
case "${1:-}" in a) J=job492.sh L=$D/adni/logs/stage492.log ;; b) J=job492b.sh L=$D/adni/logs/stage492b.log ;; *) echo "not started: which part, a or b?"; exit 1 ;; esac
[ "${2:-}" = again ] || [ ! -e $L ] || { echo "not started: part $1 has begun already"; exit 1; }
[ "${2:-}" != again ] || tail -n 1 $L | grep -q 'JOB FAILED' || { echo "not started again: part $1 has not failed"; exit 1; }
setsid nohup bash $D/stage492/$J >> $L 2>&1 < /dev/null &
sleep 3; echo "started in $(hostname)"
