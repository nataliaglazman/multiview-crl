#!/bin/bash
# Sends the processor job once.   bash go444.sh [dry]   (dry: every check, nothing sent)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
sha256sum -c --quiet frozen.sha256 || exit 1
[ -s frozen_at.txt ] || { echo "not frozen"; exit 1; }
[ -e submitted.txt ] && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "burden-s444 " <<< "$jobs" && { echo "exists already"; exit 1; }
[ "$(remote "ls -d $R/stage444/job444.sh $R/adni/stage444 2> /dev/null | wc -l" < /dev/null)" = 0 ] || { echo "sent before"; exit 1; }
[ "${1:-}" = dry ] && { echo "all checks pass, nothing sent"; exit 0; }
remote "mkdir $R/stage444" < /dev/null || exit 1
for f in RULES.md graph444.py job444.sh frozen.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage444/$f" < /dev/null && [ "$(remote "sha256sum $R/stage444/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
echo "burden-s444" >> submitted.txt
remote "runai training standard submit burden-s444 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage444/job444.sh >> $D/adni/logs/stage444.log 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
