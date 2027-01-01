#!/bin/bash
# Stage 367: copies the scripts and submits the one CPU job (no GPU). DRY=1 in front prints it only.
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: no words"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102 name=burden-s367-checks
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
[ "$(sha256sum rules367.md | cut -c1-12)" = d4ddefbc3b05 ] || { echo "REFUSED: other rules"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1"); grep -q Workload <<< "$jobs" || { echo "REFUSED: no job list"; exit 1; }
! grep -q "$name" <<< "$jobs" || { echo "REFUSED: $name exists"; exit 1; }
cmd="cd $REPO && bash $D/stage367/job367.sh >> $D/adni/logs/stage367.log 2>&1"
full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 16 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "$full"; exit 0; }
remote "mkdir $REPO/$D/stage367"
scp -q -o BatchMode=yes one367.py recount367.py job367.sh rules367.md "$HOST:$REPO/$D/stage367/"
[ "$(remote "cd $REPO/$D/stage367 && sha256sum one367.py recount367.py job367.sh rules367.md")" = "$(sha256sum one367.py recount367.py job367.sh rules367.md)" ] || { echo "REFUSED: not copied whole"; exit 1; }
remote "$full" && echo "$(date '+%F %T') submitted $name" | tee -a submitted.txt
