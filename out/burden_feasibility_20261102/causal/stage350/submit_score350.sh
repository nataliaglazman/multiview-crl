#!/bin/bash
# Stage 350: submits one CPU scoring job (no GPU). DRY=1 in front prints it only.
#   bash submit_score350.sh mock|real      mock = the scorer check on stand-in codes, before any new code is read; real needs a passed mock and thirteen DONE marks
set -euo pipefail
[ $# = 1 ] && [[ $1 = mock || $1 = real ]] || { echo "REFUSED: say mock or real"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102 R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
[ "$(sed -n '/RULES START/,/RULES END/p' NOTES.md | sha256sum | cut -c1-12)" = "$(sha rules350.md)" ] || refuse "NOTES.md holds other rules"
for f in score350.py one350.py net350.py rules350.md; do grep -q "^check \$D/stage350/$f $(sha $f)$" job_score.sh || refuse "job_score.sh is of another $f"; done
name=burden-s350-check
if [ "$1" = real ]; then
    name=burden-s350-score
    remote "tail -n 1 $R/adni/logs/stage350_mock.log" | grep -q "SCORING DONE (mock)" || refuse "the scorer check has not passed"
    [ "$(remote "cat $R/adni/logs/stage350_mock.sha")" = "$(sha job_score.sh)" ] || refuse "the scorer check was of another job_score.sh"
    n=$(remote "ls $R/adni/stage350 | grep -c '^DONE_'" || true); [ "$n" = 13 ] || refuse "$n of 13 runs done"
fi
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs"
grep -q Workload <<< "$jobs" || refuse "runai's list did not come back"
grep -q "$name " <<< "$jobs" && refuse "$name exists"
cmd="cd $REPO && bash $D/stage350/job_score.sh $1 >> $D/adni/logs/stage350_$1.log 2>&1"
full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "$full"; exit 0; }
for f in score350.py one350.py job_score.sh; do
    there=$(remote "sha256sum $R/stage350/$f 2> /dev/null | cut -c1-12")
    [ "$there" = "$(sha $f)" ] && continue
    [ "$1" = mock ] || refuse "the cluster's $f is not the checked one"
    [ -z "$there" ] || remote "mkdir -p $R/stage350/earlier && mv $R/stage350/$f $R/stage350/earlier/$f.$there"
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage350/$f"
    [ "$(remote "sha256sum $R/stage350/$f | cut -c1-12")" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
[ "$1" = real ] || remote "echo $(sha job_score.sh) > $R/adni/logs/stage350_mock.sha"
remote "$full" && echo "$(date '+%F %T') submitted $name" | tee -a submitted.txt
