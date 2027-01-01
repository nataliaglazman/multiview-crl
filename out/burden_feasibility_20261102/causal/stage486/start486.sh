#!/bin/bash
# Started inside a cluster job that is already up: job486.sh as it is, once.
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102; L=$D/adni/logs/stage486.log
[ -s $D/adni/stage481/DONE_B42 ] && [ ! -e $L ] || { echo "not started: the network is not there, or the scoring has begun already"; exit 1; }
setsid nohup bash $D/stage486/job486.sh >> $L 2>&1 < /dev/null &
sleep 3; echo "started in $(hostname)"
