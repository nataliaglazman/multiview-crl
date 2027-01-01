#!/bin/bash
# Stage 343: submits ONE CPU job (burden-s343). Only after the user's yes (NOTES.md).   DRY=1: checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q '^TRIAL DONE' trial.log && [ spots343.py -ot trial.log ] && [ recount343.py -ot trial.log ] || refuse "the code has no passed trial"
for f in spots343.py recount343.py; do grep -q "$f $(sha256sum $f | cut -c1-12)" job_s343.sh || refuse "the job names another $f"; done
[ -z "$(remote "ls -d $REPO/$D/adni/stage343 2> /dev/null")" ] || refuse "stage 343 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q "burden-s343" <<< "$jobs" && refuse "burden-s343 exists"
echo "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $REPO/$D/stage343"
for f in spots343.py recount343.py job_s343.sh; do remote "cat > $REPO/$D/stage343/$f" < "$f"; done
remote "runai training standard submit burden-s343 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 48G --cpu-memory-limit 96G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage343/job_s343.sh >> $D/adni/logs/stage343.log 2>&1\""
echo "submitted burden-s343"
