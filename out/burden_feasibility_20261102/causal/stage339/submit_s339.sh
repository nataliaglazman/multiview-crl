#!/bin/bash
# Stage 339: submits ONE CPU job (burden-s339, no training; the user's OK: 25 December 2026, NOTES.md), then starts wait_s339.sh.   DRY=1: checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "stage339/one339.py $(sha one339.py)$" job_s339.sh || refuse "the job does not name this one339.py"
grep -qxF "CHECKED one339.py $(sha one339.py) job_s339.sh $(sha job_s339.sh)" checks.txt || refuse "checks.txt has no line for these files"
[ -z "$(remote "ls -d $R/stage339 $R/adni/stage339 $R/adni/logs/stage339.log 2> /dev/null")" ] || refuse "stage 339 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s339' <<< "$jobs" && refuse "a burden-s339 job exists"
echo "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage339 $R/adni/logs"
for f in one339.py job_s339.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage339/$f"
    [ "$(remote "sha256sum $R/stage339/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage339/job_s339.sh >> $D/adni/logs/stage339.log 2>&1"
remote "runai training standard submit burden-s339 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s339"
setsid nohup bash -c "$(cat wait_s339.sh)" > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
