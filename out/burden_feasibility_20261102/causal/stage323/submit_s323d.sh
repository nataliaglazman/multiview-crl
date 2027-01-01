#!/bin/bash
# Stage 323, part 4: submits ONE CPU job (burden-s323d, no training), then starts wait_s323d.sh from memory. First checks that the tests ran on these
# files, that every file the job names is that file on the cluster, the login, and that no such job or folder exists.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage323/submit_s323d.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in studies323.py codes323.py ways323.py; do grep -q "stage323/$f $(sha $f)$" job_s323d.sh || refuse "the job does not name this $f"; done
want="CHECKED"; for f in studies323.py job_s323d.sh wait_s323d.sh; do want="$want $f $(sha $f)"; done
grep -qxF "$want" checks_d.txt || refuse "checks_d.txt has no line for these files: $want"
echo "the tests were run on these files"
list=$(grep -E '^check \$[AD]/' job_s323d.sh | grep -v 'stage323/studies323.py' | sed -e 's,^check $D/,,' -e 's,^check $A/,adni/,')
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" <<< "$list")
[ -z "$bad" ] || refuse "not the named file on the cluster: $bad"
echo "$(wc -l <<< "$list") files on the cluster are the named ones"
need="stage105/anchors.csv stage138/freesurfer.csv
bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
missing=$(remote "cd $R/adni && for f in $(tr '\n' ' ' <<< "$need"); do test -e \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
[ -z "$(remote "ls -d $R/stage323/studies323.py $R/adni/stage323d $R/adni/logs/stage323d.log 2> /dev/null")" ] || refuse "part 4 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s323d' <<< "$jobs" && refuse "a burden-s323d job exists"
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage323 $R/adni/logs"
for f in studies323.py job_s323d.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage323/$f"
    [ "$(remote "sha256sum $R/stage323/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage323/job_s323d.sh >> $D/adni/logs/stage323d.log 2>&1"
remote "runai training standard submit burden-s323d --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s323d"
setsid nohup bash -c "$(cat wait_s323d.sh)" > wait_d.log 2>&1 < /dev/null &
echo $! > wait_d.pid
echo "watcher started (PID $(cat wait_d.pid), log wait_d.log)"
