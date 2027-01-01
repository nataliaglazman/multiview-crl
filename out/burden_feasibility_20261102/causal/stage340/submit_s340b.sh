#!/bin/bash
# Stage 340: submits ONE CPU job (burden-s340-again; the user's OK 25 Dec 2026, NOTES.md).   bash submit_s340.sh
set -euo pipefail
cd "$(dirname "$0")"

HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q '^TRIAL DONE' trial_b.log || refuse "the trial has not passed"
[ spot340.py -ot trial_b.log ] && [ again340.py -ot trial_b.log ] || refuse "the code changed after the trial"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q "burden-s340-again" <<< "$jobs" && refuse "burden-s340-again exists"
remote "mkdir -p $REPO/$D/stage340 $REPO/$D/adni/stage340"
sed "s/SPOTSHA/$(sha256sum spot340.py | cut -c1-12)/; s/AGAINSHA/$(sha256sum again340.py | cut -c1-12)/" job_s340b.sh | remote "cat > $REPO/$D/stage340/job_s340b.sh"
remote "cat > $REPO/$D/stage340/spot340.py" < spot340.py
remote "cat > $REPO/$D/stage340/again340.py" < again340.py
remote "runai training standard submit burden-s340-again --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 48G --cpu-memory-limit 96G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage340/job_s340b.sh >> $D/adni/logs/stage340.log 2>&1\""
echo "submitted burden-s340-again"
