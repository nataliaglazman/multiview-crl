#!/bin/bash
# Stage 306: continues the five 64-unit runs from their saves (the user, 25 Dec, "Sure"). The same job306.sh and arguments as submit306.sh, under a new job name and with
# --backoff-limit 20: the first job ended because six restarts used up Run:ai's default limit, not because of an error.
set -euo pipefail
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102 JOB=burden-s306-c64b
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman --page-size 400 2>&1")
! grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" || { echo "STOP: not logged in"; exit 1; }
! grep -q "$JOB " <<< "$jobs" || { echo "STOP: $JOB exists"; exit 1; }
grep -qE 'burden-s306-c64 .*Failed' <<< "$jobs" || { echo "STOP: the first job is not in the state Failed"; exit 1; }
cmd="cd $REPO && bash $D/stage306/job306.sh 64 76 77 78 79 80 >> $D/stage306/logs/c64.log 2>&1"
remote "runai training standard submit $JOB --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --backoff-limit 20 \
    --node-type A100 --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted $JOB at $(date '+%F %T')"
