#!/bin/bash
# Stage 371: submits the one CPU scoring job (no GPU), once. DRY=1 in front prints it only.   bash submit371.sh
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: no words expected"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102; R=$REPO/$D
FILES="all371.py recount371.py measures371.json rules371.md"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
[ "$(sed -n '/RULES START/,/RULES END/p' NOTES.md | sha256sum | cut -c1-12)" = "$(sha rules371.md)" ] || refuse "NOTES.md holds other rules"
for f in $FILES; do grep -qF "check \$D/stage371/$f $(sha $f)" job371.sh || refuse "job371.sh is of another $f"; done
[ "$(tail -n 1 trial.log)" = "TRIAL DONE" ] || refuse "the trial has not passed"
sha256sum -c --quiet trial.sha256 || refuse "a file changed after the trial"
[ ! -e submitted.txt ] || refuse "it was submitted already: $(cat submitted.txt)"
name=burden-s371
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs"
grep -q Workload <<< "$jobs" || refuse "runai's list did not come back"
grep -q "$name " <<< "$jobs" && refuse "$name exists"
cmd="cd $REPO && bash $D/stage371/job371.sh >> $D/adni/logs/stage371.log 2>&1"
full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "$full"
[ "${DRY:-0}" = 1 ] && exit 0
there=$(remote "ls -d $R/stage371 $R/adni/stage371 $R/adni/logs/stage371.log 2> /dev/null || true")
[ -z "$there" ] || refuse "already on the cluster: $there"
remote "mkdir -p $R/stage371"
for f in $FILES job371.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage371/$f"
    [ "$(remote "sha256sum $R/stage371/$f | cut -c1-12")" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
remote "$full" && echo "$(date '+%F %T') submitted $name" | tee -a submitted.txt
