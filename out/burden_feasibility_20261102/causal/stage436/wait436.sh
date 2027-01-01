#!/bin/bash
# Waits for the one job's log to end, then brings back the group results (files that name no one).   setsid nohup bash wait436.sh > wait.log 2>&1 &
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1
source ../stage368/resources.sh
echo $$ > wait.pid; mkdir -p back; seen=
fetch() { local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/${1##*/}" < /dev/null || echo "not copied: $1 (${n:-missing})"; }
for ((i = 0; i < 2880; i++)); do
    last=$(remote "tail -n 1 $R/adni/logs/stage436.log 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-700)
    [ "$last" != "$seen" ] && { echo "$last"; seen=$last; }
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*)
        for f in logs/stage436.log stage436/{people,checks,result}.json stage436/result.txt stage436/logs/{people,codes,read,checks,seal,second,open}.log; do fetch "$f"; done
        echo "$(date '+%F %T') WATCH ENDS"; exit 0 ;; esac
    sleep 20
done
echo "no end after 16 hours"
