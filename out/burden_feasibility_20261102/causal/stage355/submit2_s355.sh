#!/bin/bash
# Stage 355: submits the check again after the fix of 20:20 GMT (NOTES.md), ONE CPU job (burden-s355-check2). The first round's code and refusal are kept as first_*.   DRY=1 in front: checks only
set -euo pipefail
cd "$(dirname "$0")"
[ $# = 0 ] || { echo "REFUSED: no arguments are known"; exit 1; }
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in spots355.py recount355.py; do grep -q "$f $(sha256sum $f | cut -c1-12)" job_s355.sh || refuse "the job names another $f"; done
[ "$(remote "tail -n 1 $R/$D/adni/logs/stage355_check.log" < /dev/null | grep -c 'CHECK FAILED: draw')" = 1 ] || refuse "the first check did not end as expected"
[ -z "$(remote "ls -d $R/$D/adni/stage355/read.json $R/$D/stage355/first_job_s355.sh 2> /dev/null" < /dev/null)" ] || refuse "a read or a second round exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) || refuse "runai: $jobs"
grep -q Workload <<< "$jobs" || refuse "runai does not answer"
grep -q "burden-s355-check2" <<< "$jobs" && refuse "burden-s355-check2 exists"
echo "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
remote "cd $R/$D && cp adni/stage355/logs/draw.log adni/stage355/logs/first_draw.log && for f in spots355.py recount355.py job_s355.sh; do mv stage355/\$f stage355/first_\$f; done" < /dev/null
for f in spots355.py recount355.py job_s355.sh; do
    remote "cat > $R/$D/stage355/$f" < "$f"
    [ "$(remote "sha256sum $R/$D/stage355/$f" < /dev/null | cut -c1-12)" = "$(sha256sum $f | cut -c1-12)" ] || refuse "$f was not copied whole"
done
remote "runai training standard submit burden-s355-check2 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $R && bash $D/stage355/job_s355.sh >> $D/adni/logs/stage355_check.log 2>&1\"" < /dev/null
echo "$(date '+%F %T') submitted burden-s355-check2" | tee -a submitted_check.txt
