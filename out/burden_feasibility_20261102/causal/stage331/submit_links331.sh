#!/bin/bash
# Stage 331, the picture: submits ONE CPU job (burden-s331-links, no training), then starts wait_links331.sh from memory. First checks that the rehearsal ran on these
# files, that every file the job names is that file on the cluster, the login, and that no such job or folder exists. The user's OK for this one job: 24 December 2026,
# "yes, submit the job to draw the adni graphs" (NOTES.md).
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage331/submit_links331.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "stage331/links331.py $(sha links331.py)$" job_links331.sh || refuse "the job does not name this links331.py"
want="CHECKED"; for f in links331.py job_links331.sh wait_links331.sh; do want="$want $f $(sha $f)"; done
grep -qxF "$want" checks_links.txt || refuse "checks_links.txt has no line for these files: $want"
echo "the rehearsal was run on these files"
list=$(grep -E '^check (\$[AD]|eval)/' job_links331.sh | grep -v 'stage331/links331.py' | sed -e 's,^check $D/,,' -e 's,^check $A/,adni/,' -e 's,^check eval/,../../eval/,')
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" <<< "$list")
[ -z "$bad" ] || refuse "not the named file on the cluster: $bad"
echo "$(grep -c ' ' <<< "$list") files on the cluster are the named ones"
need="stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv bank_n4_96"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
[ -z "$(remote "ls -d $R/stage331/links331.py $R/stage331/job_links331.sh $R/adni/stage331/links $R/adni/logs/stage331_links.log 2> /dev/null")" ] || refuse "the links already exist on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s331-links' <<< "$jobs" && refuse "a burden-s331-links job exists"
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
for f in links331.py job_links331.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage331/$f"
    [ "$(remote "sha256sum $R/stage331/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage331/job_links331.sh >> $D/adni/logs/stage331_links.log 2>&1"
remote "runai training standard submit burden-s331-links --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s331-links"
setsid nohup bash -c "$(cat wait_links331.sh)" > wait_links.log 2>&1 < /dev/null &
echo $! > wait_links.pid
echo "watcher started (PID $(cat wait_links.pid), log wait_links.log)"
