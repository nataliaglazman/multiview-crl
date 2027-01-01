#!/bin/bash
# Stage 357 parts B and C: submits ONE CPU job (burden-s357, no training), then starts wait_s357.sh from memory. First checks that the tests ran on these files, that every file
# the job names is that file on the cluster, the login, and that no such job or folder exists. Only on the user's OK.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage357/submit_s357.sh      # checks only
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: no arguments; DRY=1 in front for checks only"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
MINE="score357.py codes357.json"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in $MINE; do grep -q "stage357/$f $(sha $f)$" job_s357.sh || refuse "the job does not name this $f"; done
want="CHECKED"; for f in $MINE job_s357.sh wait_s357.sh; do want="$want $f $(sha $f)"; done
grep -qxF "$want" checks.txt || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
list=$(grep -E '^check \$[AD]/' job_s357.sh | grep -v 'stage357/' | sed -e 's,^check $D/,,' -e 's,^check $A/,adni/,')
list="$list
$(python3 -c "import json; [print('adni/' + v['file'], v['sha']) for f in ('codes357.json', '../stage347/codes347.json') for k in json.load(open(f)).values() for v in k.values()]")"
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" <<< "$list")
[ -z "$bad" ] || refuse "not the named file on the cluster: $bad"
echo "$(wc -l <<< "$list") files on the cluster are the named ones"
need="stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
[ -z "$(remote "ls -d $R/stage357 $R/adni/stage357 $R/adni/logs/stage357.log 2> /dev/null")" ] || refuse "stage 357 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s357' <<< "$jobs" && refuse "a burden-s357 job exists"
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage357 $R/adni/logs"
for f in $MINE job_s357.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage357/$f"
    [ "$(remote "sha256sum $R/stage357/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage357/job_s357.sh >> $D/adni/logs/stage357.log 2>&1"
remote "runai training standard submit burden-s357 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 8 --cpu-core-limit 16 \
    --cpu-memory-request 32G --cpu-memory-limit 64G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s357"
setsid nohup bash -c "$(cat wait_s357.sh)" > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "watcher started (PID $(cat wait.pid), log wait.log)"
