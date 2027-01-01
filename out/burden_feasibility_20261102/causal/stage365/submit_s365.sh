#!/bin/bash
# Stage 365: submits ONE CPU job (burden-s365, no training, no GPU), then starts wait_s365.sh from memory. First checks that the tests ran on these files, that
# every file the job names is that file on the cluster, the login, and that no such job or folder exists.
#   DRY=1 bash submit_s365.sh      # checks only
#   bash submit_s365.sh            # needs go.txt: the approval for this very step, in words
set -euo pipefail
cd "$(dirname "$0")"
[ $# = 0 ] || { echo "REFUSED: no words are taken; DRY=1 goes in front"; exit 1; }
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D FILES="five365.py read365.py parts323d.sha256 job_s365.sh"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in five365.py read365.py parts323d.sha256; do grep -q "stage365/$f $(sha $f)$" job_s365.sh || refuse "the job does not name this $f"; done
want="CHECKED"; for f in $FILES; do want="$want $f $(sha $f)"; done
grep -qxF "$want" checks.txt || refuse "checks.txt has no line for these files: $want"
list=$(grep -E '^check \$[AD]/' job_s365.sh | grep -v 'stage365/' | sed -e 's,^check $D/,,' -e 's,^check $A/,adni/,')
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" <<< "$list")
[ -z "$bad" ] || refuse "not the named file on the cluster: $bad"
echo "$(wc -l <<< "$list") files on the cluster are the named ones"
bad=$(remote "cd $R/adni/stage323d/parts && sha256sum --quiet -c - 2>&1 | head -n 3" < parts323d.sha256)
[ -z "$bad" ] || refuse "stage 323's parts: $bad"
echo "stage 323's 150 parts are the named ones"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
[ -z "$(remote "ls -d $R/stage365 $R/adni/stage365 $R/adni/logs/stage365.log 2> /dev/null || true")" ] || refuse "stage 365 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s365' <<< "$jobs" && refuse "a burden-s365 job exists"
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
[ -s go.txt ] || refuse "go.txt with the approval is not there"
remote "mkdir -p $R/stage365 $R/adni/logs"
for f in $FILES; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage365/$f"
    [ "$(remote "sha256sum $R/stage365/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage365/job_s365.sh >> $D/adni/logs/stage365.log 2>&1"
remote "runai training standard submit burden-s365 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s365"
setsid nohup bash -c "$(cat wait_s365.sh)" > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "watcher started (PID $(cat wait.pid), log wait.log)"
