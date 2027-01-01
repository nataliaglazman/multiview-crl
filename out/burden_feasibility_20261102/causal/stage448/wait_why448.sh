#!/bin/bash
cd "$(dirname "$0")"; source ../stage368/resources.sh; seen=${1:-0}
for i in $(seq 600); do
    n=$(remote "wc -l < $R/adni/logs/stage448w.log" < /dev/null 2> /dev/null)
    [ "${n:-0}" -gt "$seen" ] && { remote "tail -n +$((seen + 1)) $R/adni/logs/stage448w.log" < /dev/null; exit; }
    sleep 15
done
