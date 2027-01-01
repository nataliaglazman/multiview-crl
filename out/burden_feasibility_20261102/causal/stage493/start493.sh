#!/bin/bash
# Started inside a cluster job that is already up: check493.sh as it is, once.
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102; L=$D/adni/logs/stage493_check.log
[ -s $D/adni/stage481/DONE_B42 ] && [ ! -e $L ] || { echo "not started: stage 481's network is not there, or the check has begun already"; exit 1; }
setsid nohup bash $D/stage493/check493.sh >> $L 2>&1 < /dev/null &
sleep 3; echo "started in $(hostname)"
