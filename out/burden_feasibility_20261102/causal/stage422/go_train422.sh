#!/bin/bash
# Stage 422 part B: sends one training job (usual or auto), once.   DRY=1 bash go_train422.sh usual|auto   shows it only
# Refuses unless the rules are frozen, the set's report is good, the files on the cluster are the frozen ones, and no job of the project's other threads waits for a card.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
KIND=${1:-}; [ $# = 1 ] && [[ "$KIND" =~ ^(usual|auto)$ ]] || { echo "usage: [DRY=1] bash go_train422.sh usual|auto"; exit 1; }
source ../stage368/resources.sh
die() { echo "$(date '+%F %T') NOT SENT: $*"; exit 1; }
NAME=burden-s422-$KIND LOG=stage422_$KIND.log
sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"
grep -qxF "$NAME" submitted.txt 2> /dev/null && die "sent before"
remote "cd $R/stage422 && sha256sum -c --quiet train.sha256 && sha256sum RULES.md job_train422.sh | cut -c1-64" < /dev/null | cmp -s - <(sha256sum RULES.md job_train422.sh | cut -c1-64) || die "the cluster's files differ"
[ "$(remote "test -e $R/adni/logs/$LOG && echo there || echo none" < /dev/null)" = none ] || die "$LOG exists or no answer"
list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" || die "Run:ai does not answer"
grep -q "$NAME " <<< "$list" && die "$NAME exists"
waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | grep -v '^burden-s422' | tr '\n' ' ')
[ -z "$waiting" ] || die "waiting behind: $waiting"
cmd="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage422/job_train422.sh $KIND >> $D/adni/logs/$LOG 2>&1\""
[ -n "${DRY:-}" ] && { echo "would send: $cmd"; exit 0; }
out=$(remote "$cmd" 2>&1 < /dev/null) || die "refused: $(tail -n 1 <<< "$out" | cut -c1-200)"
echo "$NAME" >> submitted.txt; echo "$(date '+%F %T') sent $NAME"
