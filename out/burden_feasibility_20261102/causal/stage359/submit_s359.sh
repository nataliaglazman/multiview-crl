#!/bin/bash
# Stage 359: submits ONE CPU job (burden-s359, no training), then starts wait_s359.sh from memory. First checks that the tests ran on these files, that every file
# the job names is that file on the cluster, the login, and that no such job or folder exists. Only on the user's OK.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage359/submit_s359.sh      # checks only
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: no arguments; DRY=1 in front for checks only"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
MINE="score359.py"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in $MINE; do grep -q "stage359/$f $(sha $f)$" job_s359.sh || refuse "the job does not name this $f"; done
want="CHECKED"; for f in $MINE job_s359.sh wait_s359.sh; do want="$want $f $(sha $f)"; done
grep -qxF "$want" checks.txt || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
list=$(grep -E '^check \$[AD]/' job_s359.sh | grep -v 'stage359/' | sed -e 's,^check $D/,,' -e 's,^check $A/,adni/,')
list="$list
$(python3 -c "import json; kinds = {'../stage328/codes328.json': ['R1', 'P1', 'P1t'] + [a + str(w) + b for w in (256, 128, 64) for a, b in (('R', ''), ('P', ''), ('P', 't'))], '../stage347/codes347.json': ['C512', 'C256', 'C128', 'C64'], '../stage357/codes357.json': ['O512']}; [print('adni/' + v['file'], v['sha']) for f, ks in kinds.items() for d in [json.load(open(f))] for k in ks for v in d[k].values()]")"
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" <<< "$list")
[ -z "$bad" ] || refuse "not the named file on the cluster: $bad"
echo "$(wc -l <<< "$list") files on the cluster are the named ones"
[ -z "$(remote "ls -d $R/stage359 $R/adni/stage359 $R/adni/logs/stage359.log 2> /dev/null")" ] || refuse "stage 359 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s359' <<< "$jobs" && refuse "a burden-s359 job exists"
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage359 $R/adni/logs"
for f in $MINE job_s359.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage359/$f"
    [ "$(remote "sha256sum $R/stage359/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage359/job_s359.sh >> $D/adni/logs/stage359.log 2>&1"
remote "runai training standard submit burden-s359 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 8 --cpu-core-limit 16 \
    --cpu-memory-request 32G --cpu-memory-limit 64G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s359"
setsid nohup bash -c "$(cat wait_s359.sh)" > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "watcher started (PID $(cat wait.pid), log wait.log)"
