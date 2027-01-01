#!/bin/bash
# Submits stage 314's one CPU job, which the user approved on 22 December ("yes" to "... then run it as one CPU job on the saved ADNI codes,
# with no training?"). Checks the files,
# the login, and that no such job or folder exists; copies the code; submits ONE CPU job. submit_s312.sh, adapted.
#   DRY=1 bash submit_sNNN.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
N=314
MAIN=ways314.py
S=$D/causal/stage$N
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
bash -n $S/job_s$N.sh
grep -q "$MAIN $(sha256sum $S/$MAIN | cut -c1-12)$" $S/job_s$N.sh || { echo "the job does not name this $MAIN"; exit 1; }
grep '^check \$D/' $S/job_s$N.sh | grep -v "stage$N/" | sed "s,^check \$D/,," > /tmp/s${N}_mods.$$
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" < /tmp/s${N}_mods.$$)
n=$(wc -l < /tmp/s${N}_mods.$$); rm -f /tmp/s${N}_mods.$$
[ -z "$bad" ] || { echo "not the checked version on the cluster: $bad"; exit 1; }
echo "$n modules on the cluster are the checked ones"
need=$(tr '\n' ' ' < $S/needs.txt)
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage$N && test ! -e $R/stage$N" || { echo "stage$N/ or adni/stage$N already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s$N" <<< "$jobs"; then echo "a burden-s$N job already exists"; exit 1; fi
echo "checks passed: $(wc -w <<< "$need") inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage$N $R/adni/stage$N $R/adni/logs"
for f in job_s$N.sh $MAIN; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage$N/$f"
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage$N/$f" | cut -c1-64)" ] || { echo "$f copied wrongly"; exit 1; }
done
cmd="cd $REPO && bash $D/stage$N/job_s$N.sh > $D/adni/logs/stage$N.log 2>&1"
remote "runai training standard submit burden-s$N --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s$N"
