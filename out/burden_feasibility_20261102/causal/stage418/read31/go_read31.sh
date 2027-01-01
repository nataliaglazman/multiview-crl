#!/bin/bash
# sends the price job once; waits; brings back group results
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../../stage368/resources.sh"; CPU="$CPU --exclude-node dgxa100-c"
sha256sum -c --quiet frozen_read31.sha256 || exit 1
NAME=burden-s418-read31 LOG=stage418read31.log
grep -qxF $NAME ../submitted.txt && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "$NAME " <<< "$jobs" && { echo "exists already"; exit 1; }
remote "mkdir $R/stage418read31 $R/adni/stage418read31" < /dev/null || exit 1
for f in RULES.md read31.py job_read31.sh frozen_read31.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage418read31/$f" < /dev/null && [ "$(remote "sha256sum $R/stage418read31/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
echo $NAME >> ../submitted.txt
remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418read31/job_read31.sh >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
bash ../watch_jobs.sh $LOG
mkdir -p back
for f in result.txt result.json; do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage418read31/$f" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage418read31/$f" back/ < /dev/null || echo "not copied: $f"
done
cat back/result.txt
