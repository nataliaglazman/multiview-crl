#!/bin/bash
# Stage 369: submits ONE CPU job (burden-s369, no training, no GPU; the user's OK is in RULES.md), then starts wait369.sh from memory.
#   DRY=1 bash submit369.sh      # checks only
#   bash submit369.sh
set -euo pipefail
cd "$(dirname "$0")"
[ $# = 0 ] || { echo "REFUSED: no words are taken; DRY=1 goes in front"; exit 1; }
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D FILES="hip369.py count369.py job369.sh"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
[ "$(sha RULES.md)" = f41d0ab8e03e ] || refuse "the rules are not the frozen ones"
for f in hip369.py count369.py; do grep -q "stage369/$f $(sha $f)$" job369.sh || refuse "the job does not name this $f"; done
grep -qxF "hip369.py $(sha hip369.py) count369.py $(sha count369.py)" trial.txt && grep -qx "TRIAL PASSES" trial.txt || refuse "no passed trial of these files"
list=$(grep -E '^check \$[AD]/' job369.sh | grep -v 'stage369/' | sed -e 's,^check $D/,,' -e 's,^check $A/,adni/,')
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" <<< "$list")
[ -z "$bad" ] || refuse "not the named file on the cluster: $bad"
echo "$(wc -l <<< "$list") files on the cluster are the named ones"
[ -z "$(remote "ls -d $R/stage369 $R/adni/stage369 $R/adni/logs/stage369.log 2> /dev/null || true")" ] || refuse "stage 369 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then refuse "runai is not logged in"; fi
if grep -q 'burden-s369' <<< "$jobs"; then refuse "a burden-s369 job exists"; fi
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage369 $R/adni/logs"
for f in $FILES; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage369/$f"
    [ "$(remote "sha256sum $R/stage369/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage369/job369.sh >> $D/adni/logs/stage369.log 2>&1"
remote "runai training standard submit burden-s369 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "$(date '+%F %T') submitted burden-s369"
setsid nohup bash -c "$(cat wait369.sh)" > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "watcher started (PID $(cat wait.pid), log wait.log)"
