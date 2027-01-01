#!/bin/bash
# sends part AB: 2 mm seed 42 first, then the rest; brings back group results
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
sha256sum -c --quiet frozen_ab.sha256 || exit 1
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
for f in RULES_AB.md ab_bends.py job_ab.sh older_ab.sha256 frozen_ab.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage418bends/$f" < /dev/null && [ "$(remote "sha256sum $R/stage418bends/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
send() {
    NAME=burden-s418-abb-$1-$2
    grep -qxF $NAME ../submitted.txt && { echo "$NAME sent before"; exit 1; }
    grep -q "$NAME " <<< "$jobs" && { echo "$NAME exists already"; exit 1; }
    echo $NAME >> ../submitted.txt
    remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418bends/job_ab.sh $1 $2 >> $D/adni/logs/stage418ab-$1-$2.log 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
}
send 2 42; bash ../watch_jobs.sh stage418ab-2-42.log
remote "grep -q 'JOB DONE' $R/adni/logs/stage418ab-2-42.log" < /dev/null || { echo "THE FIRST PART FAILED"; exit 1; }
for j in "2 1" "2 2" "1 42" "1 1" "1 2" "1 3" "1 4" "1 5"; do send $j; done
for j in 2-1 2-2 1-42 1-1 1-2 1-3 1-4 1-5; do bash ../watch_jobs.sh stage418ab-$j.log; done
mkdir -p back
n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage418ab/best_step.txt" < /dev/null)
[ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage418ab/best_step.txt" back/ < /dev/null
echo "AB ENDED"
