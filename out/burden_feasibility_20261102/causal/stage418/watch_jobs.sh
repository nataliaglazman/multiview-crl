#!/bin/bash
# waits until one of the named cluster logs ends; prints its last lines
cd "$(dirname "$0")"; source ../stage368/resources.sh
for ((n = 0; n < 220; n++)); do
    for l in "$@"; do
        x=$(remote "tail -n 1 $R/adni/logs/$l 2> /dev/null" < /dev/null | tr -d '\000')
        case "$x" in *"JOB DONE"* | *"JOB FAILED"*) echo "$l: $x" | cut -c1-400; exit 0 ;; esac
    done
    sleep 30
done
echo "still running after $n looks"
