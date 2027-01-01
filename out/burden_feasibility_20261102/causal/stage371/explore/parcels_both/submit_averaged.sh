#!/bin/bash
# Submits the one small CPU job (no GPU), once. DRY=1 in front prints it only.   bash submit_averaged.sh
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: no words expected"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102; R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
[ ! -e submitted_averaged.txt ] || refuse "it was submitted already: $(cat submitted_averaged.txt)"
for f in averaged371.py parcel_rows.py; do grep -qF "check \$H/$f $(sha256sum $f | cut -c1-12)" job_averaged.sh || refuse "job_averaged.sh is of another $f"; done
name=burden-s371avg
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs"
grep -q Workload <<< "$jobs" || refuse "runai's list did not come back"
grep -q "$name " <<< "$jobs" && refuse "$name exists"
cmd="cd $REPO && bash $D/stage371/averaged/job_averaged.sh >> $D/adni/logs/stage371avg.log 2>&1"
full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 8 --cpu-core-limit 8 --cpu-memory-request 16G --cpu-memory-limit 32G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "$full"
[ "${DRY:-0}" = 1 ] && exit 0
there=$(remote "ls -d $R/adni/stage371avg $R/adni/logs/stage371avg.log $R/stage371/averaged 2> /dev/null || true")
[ -z "$there" ] || refuse "already on the cluster: $there"
remote "mkdir $R/stage371/averaged"
for f in averaged371.py parcel_rows.py job_averaged.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage371/averaged/$f"
    [ "$(remote "sha256sum $R/stage371/averaged/$f | cut -c1-12")" = "$(sha256sum $f | cut -c1-12)" ] || refuse "$f was not copied whole"
done
remote "$full" && echo "$(date '+%F %T') submitted $name" | tee -a submitted_averaged.txt
