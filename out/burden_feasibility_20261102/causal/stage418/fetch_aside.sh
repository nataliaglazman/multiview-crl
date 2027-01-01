#!/bin/bash
# Waits for the running side-by-side job (its first watcher was stopped by the 2-hour limit) and brings back its group results.
cd "$(dirname "$0")"; source ../stage368/resources.sh
for ((n = 0; n < 220; n++)); do
    last=$(remote "tail -n 1 $R/adni/logs/stage418s2.log" < /dev/null | tr -d '\000')
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) break ;; esac; sleep 30
done
echo "$last"; mkdir -p back_s2
for f in logs/stage418s2.log stage418s2/result.{txt,json}; do
    n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" back_s2/ < /dev/null || echo "not copied: $f (${n:-missing})"
done
echo "FETCH DONE"
