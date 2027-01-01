#!/bin/bash
# Sends the two processor jobs once.   bash go433.sh [dry]   (dry: every check, nothing sent)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
sha256sum -c --quiet frozen.sha256 || exit 1
[ -s frozen_at.txt ] || { echo "not frozen"; exit 1; }
[ -e submitted.txt ] && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "burden-s433" <<< "$jobs" && { echo "exists already"; exit 1; }
[ "$(remote "ls -d $R/stage433 $R/adni/stage433 2> /dev/null | wc -l" < /dev/null)" = 0 ] || { echo "a folder of this stage is there already"; exit 1; }
[ "${1:-}" = dry ] && { echo "all checks pass, nothing sent"; exit 0; }
remote "mkdir $R/stage433" < /dev/null || exit 1
for f in RULES.md bio433.py again433.py job433.sh frozen.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage433/$f" < /dev/null && [ "$(remote "sha256sum $R/stage433/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
for w in graph read; do
    echo "burden-s433-$w" >> submitted.txt
    remote "runai training standard submit burden-s433-$w --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage433/job433.sh $w >> $D/adni/logs/stage433_$w.log 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
done
