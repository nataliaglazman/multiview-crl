#!/bin/bash
# Starts the watcher again when it ended only because the cluster didn't answer (go464.sh never sends a job twice). Any other end stays an end.   setsid nohup bash keep464.sh > /dev/null 2>&1 &
cd "$(dirname "$0")" || exit 1
for n in $(seq 200); do
    bash go464.sh >> watch.log 2>&1
    tail -n 1 watch.log | grep -q "not answer\|was not copied whole" || exit 0
    sleep 300
done
echo "$(date '+%F %H:%M:%S') WATCHER STOPS: the cluster did not answer 200 times" >> watch.log
