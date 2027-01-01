#!/bin/bash
# Sends the processor job once.   bash go448.sh [dry]   (dry: every check, nothing sent)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh; CPU="${CPU/--cpu-core-request 16/--cpu-core-request 24}"
sha256sum -c --quiet frozen_why.sha256 || exit 1
[ -s frozen_why_at.txt ] || { echo "not frozen"; exit 1; }
[ -e submitted_why.txt ] && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "burden-s448w " <<< "$jobs" && { echo "exists already"; exit 1; }
[ "$(remote "ls -d $R/stage448/job_why448.sh $R/adni/stage448/why_codes.json 2> /dev/null | wc -l" < /dev/null)" = 0 ] || { echo "sent before"; exit 1; }
[ "${1:-}" = dry ] && { echo "all checks pass, nothing sent"; exit 0; }
for f in RULES_why.md why448b.py test_why448.py job_why448.sh frozen_why.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage448/$f" < /dev/null && [ "$(remote "sha256sum $R/stage448/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
echo "burden-s448w" >> submitted_why.txt
remote "runai training standard submit burden-s448w --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage448/job_why448.sh >> $D/adni/logs/stage448w.log 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
