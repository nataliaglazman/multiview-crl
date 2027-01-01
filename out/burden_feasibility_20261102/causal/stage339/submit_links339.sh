#!/bin/bash
# Stage 339, the picture: submits ONE short CPU job (burden-s339-links). Only after the user's yes (NOTES.md).   DRY=1: checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q '^TRIAL DONE' trial_links.log && [ links339.py -ot trial_links.log ] || refuse "links339.py has no passed trial"
grep -q "links339.py $(sha256sum links339.py | cut -c1-12)" job_links339.sh || refuse "the job names another links339.py"
[ -z "$(remote "ls -d $REPO/$D/adni/stage339/links 2> /dev/null")" ] || refuse "the links already exist on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q "burden-s339-links" <<< "$jobs" && refuse "burden-s339-links exists"
echo "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
for f in links339.py job_links339.sh; do remote "cat > $REPO/$D/stage339/$f" < "$f"; done
remote "runai training standard submit burden-s339-links --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 8 --cpu-core-limit 16 \
    --cpu-memory-request 48G --cpu-memory-limit 96G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage339/job_links339.sh >> $D/adni/logs/stage339_links.log 2>&1\""
echo "submitted burden-s339-links"
