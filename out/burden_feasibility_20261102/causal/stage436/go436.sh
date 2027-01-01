#!/bin/bash
# Copies the frozen files, checks them there, sends the ONE processor job, once.   DRY=1 bash go436.sh: every check, nothing copied or sent
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1
source ../stage368/resources.sh
FILES="RULES.md export_visits.py score_visits.py recount_visits.py world_visits.py job_visits.sh older.sha256 tested.sha256"
sha256sum -c --quiet tested.sha256 || { echo "a frozen file changed"; exit 1; }
[ -e submitted.txt ] && { echo "sent before"; exit 1; }
list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" || { echo "Run:ai does not answer"; exit 1; }
grep -q "burden-s436" <<< "$list" && { echo "the job exists already"; exit 1; }
[ "$(remote "ls -d $R/stage436 $R/adni/stage436 $R/adni/logs/stage436.log 2> /dev/null | wc -l" < /dev/null)" = 0 ] || { echo "something of this stage is there already"; exit 1; }
remote "cd $R && sha256sum -c --quiet -" < older.sha256 || { echo "an older file on the cluster differs"; exit 1; }
[ -n "${DRY:-}" ] && { echo "all checks pass, nothing sent"; exit 0; }
remote "mkdir $R/stage436" < /dev/null || exit 1
for f in $FILES; do scp -q -o BatchMode=yes "$f" "$HOST:$R/stage436/$f" < /dev/null || { echo "$f not copied"; exit 1; }; done
remote "cd $R/stage436 && sha256sum -c --quiet tested.sha256" < /dev/null || { echo "a copy differs"; exit 1; }
echo burden-s436 >> submitted.txt
remote "runai training standard submit burden-s436 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $NO_H --cpu-core-request 16 --cpu-core-limit 16 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage436/job_visits.sh >> $D/adni/logs/stage436.log 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-200
date '+%F %T sent'
