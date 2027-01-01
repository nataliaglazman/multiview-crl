#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1; source ../../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
NAME=burden-s418-five3 LOG=stage418five3.log
grep -qxF $NAME ../submitted.txt && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || exit 1
grep -q "$NAME " <<< "$jobs" && exit 1
remote "cp $R/adni/stage418five/result.txt $R/adni/stage418five/result_first.txt" < /dev/null
scp -q job_five3.sh "$HOST:$R/stage418five/job_five3.sh" < /dev/null || exit 1
echo $NAME >> ../submitted.txt
remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418five/job_five3.sh third >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
bash ../watch_jobs.sh $LOG
for f in result.txt result.json; do
  n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage418five/$f" < /dev/null); [ "$n" = 0 ] && scp -q "$HOST:$R/adni/stage418five/$f" back/three_$f < /dev/null
done; cat back/three_result.txt
