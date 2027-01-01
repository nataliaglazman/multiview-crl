#!/bin/bash
# waits for the job's last line; brings back group results only
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh
bash ../stage418/watch_jobs.sh stage429.log
mkdir -p back
for f in result.txt result.json madeup.txt gate.json logs/read.log logs/gate.log; do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage429/$f" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage429/$f" back/ < /dev/null || echo "not copied: $f"
done
