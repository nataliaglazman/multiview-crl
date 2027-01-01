#!/bin/bash
# Stage 366: submits the one CPU scoring job (no GPU). DRY=1 in front prints it only.   bash submit366.sh
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: no words expected"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102; R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
sha256sum -c --quiet frozen.sha256 || refuse "the rules or the scorer changed after the freeze"
[ "$(sed -n '/RULES START/,/RULES END/p' NOTES.md | sha256sum | cut -c1-12)" = "$(sha rules366.md)" ] || refuse "NOTES.md holds other rules"
for f in one366.py rules366.md; do grep -q "^check \$D/stage366/$f $(sha $f)$" job_score.sh || refuse "job_score.sh is of another $f"; done
[ "$(tail -n 1 trial.log)" = "TRIAL DONE" ] || refuse "the trial has not passed"
name=burden-s366
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs"
grep -q Workload <<< "$jobs" || refuse "runai's list did not come back"
grep -q "$name " <<< "$jobs" && refuse "$name exists"
cmd="cd $REPO && bash $D/stage366/job_score.sh >> $D/adni/logs/stage366.log 2>&1"
full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "$full"; exit 0; }
remote "mkdir -p $R/stage366"
for f in one366.py rules366.md job_score.sh; do
    there=$(remote "sha256sum $R/stage366/$f 2> /dev/null | cut -c1-12")
    [ "$there" = "$(sha $f)" ] && continue
    [ -z "$there" ] || remote "mkdir -p $R/stage366/earlier && mv $R/stage366/$f $R/stage366/earlier/$f.$there"
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage366/$f"
    [ "$(remote "sha256sum $R/stage366/$f | cut -c1-12")" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
remote "$full" && echo "$(date '+%F %T') submitted $name" | tee -a submitted.txt
