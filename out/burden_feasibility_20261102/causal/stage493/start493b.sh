#!/bin/bash
# Started inside a cluster job that is already up: score493b.sh as it is, once for a set of copies.   bash start493b.sh 42 [1 2]
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102; L=$D/adni/logs/stage493_score_$(tr ' ' '_' <<< "$*").log
for s in "$@"; do [ -s $D/adni/stage493/net/DONE_s$s ] || { echo "not started: copy $s is not trained"; exit 1; }; done
[ ! -e $L ] || { echo "not started: this scoring has begun already"; exit 1; }
setsid nohup bash $D/stage493/score493b.sh "$@" >> $L 2>&1 < /dev/null &
sleep 3; echo "started in $(hostname)"
