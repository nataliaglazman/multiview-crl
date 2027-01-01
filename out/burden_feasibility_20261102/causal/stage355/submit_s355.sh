#!/bin/bash
# Stage 355: submits ONE CPU job (burden-s355-check). Approved 26 Dec 2026, 19:39 GMT (NOTES.md).   DRY=1 in front: checks only
set -euo pipefail
cd "$(dirname "$0")"
[ $# = 0 ] || { echo "REFUSED: no arguments are known"; exit 1; }
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q '^TRIAL DONE' trial355.log && [ spots355.py -ot trial355.log ] && [ recount355.py -ot trial355.log ] || refuse "the code has no passed trial"
for f in spots355.py recount355.py; do grep -q "$f $(sha256sum $f | cut -c1-12)" job_s355.sh || refuse "the job names another $f"; done
[ -z "$(remote "ls -d $REPO/$D/adni/stage355 $REPO/$D/stage355 2> /dev/null")" ] || refuse "stage 355 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q "burden-s355" <<< "$jobs" && refuse "a job of stage 355 exists"
echo "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $REPO/$D/stage355"
for f in spots355.py recount355.py job_s355.sh; do
    remote "cat > $REPO/$D/stage355/$f" < "$f"
    [ "$(remote "sha256sum $REPO/$D/stage355/$f" < /dev/null | cut -c1-12)" = "$(sha256sum $f | cut -c1-12)" ] || refuse "$f was not copied whole"
done
remote "runai training standard submit burden-s355-check --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage355/job_s355.sh >> $D/adni/logs/stage355_check.log 2>&1\""
echo "$(date '+%F %T') submitted burden-s355-check" | tee submitted_check.txt
