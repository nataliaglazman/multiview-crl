#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1; source ../../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
NAME=burden-s418-halved LOG=stage418halved.log
grep -qxF $NAME ../submitted.txt && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || exit 1
grep -q "$NAME " <<< "$jobs" && exit 1
remote "mkdir $R/stage418halved" < /dev/null || exit 1
for f in halved418.py job_halved.sh; do scp -q $f "$HOST:$R/stage418halved/$f" < /dev/null || exit 1; done
echo $NAME >> ../submitted.txt
remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418halved/job_halved.sh >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
bash ../watch_jobs.sh $LOG
remote "tail -n 4 $R/adni/logs/$LOG | cut -c1-900" < /dev/null
