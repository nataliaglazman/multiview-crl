#!/bin/bash
# Sends the job once.  bash go.sh        shows what would be sent
#                      SEND=yes bash go.sh   sends it; only after Natalia's own yes
set -uo pipefail
[ $# = 0 ] || { echo "no arguments: SEND=yes goes in front"; exit 1; }
cd "$(dirname "$0")" || exit 1; source ../../stage368/resources.sh
NAME=burden-s418-own LOG=stage418own.log FILES="own418.py job_own.sh RULES.md frozen_own.sha256"
sha256sum -c --quiet frozen_own.sha256 || exit 1
RUN="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418own/job_own.sh >> $D/adni/logs/$LOG 2>&1\""
[ "${SEND:-}" = yes ] || { echo "NOT SENT. Copies $FILES to $R/stage418own, then: $RUN"; exit 0; }
grep -qxF $NAME ../submitted.txt && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "cannot list the jobs"; exit 1; }
grep -q "$NAME " <<< "$jobs" && { echo "a job of that name exists"; exit 1; }
remote "mkdir $R/stage418own" < /dev/null || exit 1
for f in $FILES; do scp -q $f "$HOST:$R/stage418own/$f" < /dev/null || exit 1; done
remote "cd $R/stage418own && sha256sum -c --quiet frozen_own.sha256" < /dev/null || exit 1
echo $NAME >> ../submitted.txt
remote "$RUN" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
bash ../watch_jobs.sh $LOG
remote "cat $R/adni/stage418own/result.txt || tail -n 4 $R/adni/logs/$LOG" < /dev/null | cut -c1-1200
