#!/bin/bash
# Stage 371, Part B: submits the one CPU job (no GPU), once, after the read-through. DRY=1 in front prints it only.   bash submit371b.sh
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: no words expected"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102; R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
[ "$(sed -n '/PART B START/,/PART B END/p' NOTES.md | sha256sum | cut -c1-12)" = "$(sha rules371b.md)" ] || refuse "NOTES.md holds other rules"
for f in all371.py refit371.py rules371b.md; do grep -qF "check \$D/stage371/$f $(sha $f)" job371b.sh || refuse "job371b.sh is of another $f"; done
[ "$(tail -n 1 trialb.log)" = "TRIAL B DONE" ] || refuse "the trial has not passed"
sha256sum -c --quiet trialb.sha256 || refuse "a file changed after the trial"
[ ! -e submittedb.txt ] || refuse "it was submitted already: $(cat submittedb.txt)"
name=burden-s371b
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs"
grep -q Workload <<< "$jobs" || refuse "runai's list did not come back"
grep -q "$name " <<< "$jobs" && refuse "$name exists"
cmd="cd $REPO && bash $D/stage371/job371b.sh >> $D/adni/logs/stage371b.log 2>&1"
full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "$full"
[ "${DRY:-0}" = 1 ] && exit 0
there=$(remote "ls -d $R/adni/stage371b $R/adni/logs/stage371b.log $R/stage371/refit371.py $R/stage371/rules371b.md $R/stage371/job371b.sh 2> /dev/null || true")
[ -z "$there" ] || refuse "already on the cluster: $there"
for f in refit371.py rules371b.md job371b.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage371/$f"
    [ "$(remote "sha256sum $R/stage371/$f | cut -c1-12")" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
remote "$full" && echo "$(date '+%F %T') submitted $name" | tee -a submittedb.txt
