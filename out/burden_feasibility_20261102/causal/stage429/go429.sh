#!/bin/bash
# sends the one job once; waits; brings back group results
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
[ $# = 0 ] || { echo "no words are taken"; exit 1; }
sha256sum -c --quiet frozen_429.sha256 || exit 1
NAME=burden-s429 LOG=stage429.log
[ -e submitted.txt ] && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "$NAME " <<< "$jobs" && { echo "exists already"; exit 1; }
remote "mkdir $R/stage429" < /dev/null || exit 1
for f in RULES.md SETUP.md AMENDMENT.md extra429.py groups419.json job429.sh frozen_429.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage429/$f" < /dev/null && [ "$(remote "sha256sum $R/stage429/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
echo $NAME > submitted.txt
remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage429/job429.sh >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
bash fetch429.sh
