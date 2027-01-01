#!/bin/bash
# Test 1: copies the script to the cluster, submits ONE CPU job and starts wait.sh. Run on the lab PC, from causal/stageNNN.
# Without "go" it only checks, and changes nothing anywhere. "go" only after the user's yes to that step.
#
#   bash submit.sh checks [go]      the checks: real people and codes, no real score
#   bash submit.sh score [go]       the real scores. Needs its own yes, and the checks must have passed
set -euo pipefail
cd "$(dirname "$0")"
STEP=${1:-} GO=${2:-} N=$(basename "$PWD") FILES="region_adds.py load_real.py codes.json job.sh"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D NAME=burden-s${N#stage}-$STEP PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
[[ $N =~ ^stage[0-9]+$ ]] || refuse "this folder must be called stageNNN, with the claimed number"
case $STEP in checks) set_go= ;; score) set_go="APPROVED=yes " ;; *) refuse "say checks or score" ;; esac
here=$(sha256sum $FILES | awk '{print $1}')
there=$(remote "cd $R/$N 2> /dev/null && sha256sum $FILES 2> /dev/null | awk '{print \$1}'; true")
if [ "$STEP" = checks ]; then
    [ -z "$(remote "ls -d $R/$N $R/adni/$N $R/adni/logs/$N.log 2> /dev/null; true")" ] || refuse "$N is already on the cluster"
else
    [ "$here" = "$there" ] || refuse "the files on the cluster are not these"
    remote "grep -q '\"passed\": true' $R/adni/$N/out/checks.json 2> /dev/null" || refuse "the checks have not passed"
    [ -z "$(remote "ls -d $R/adni/$N/out/score.json 2> /dev/null; true")" ] || refuse "the scores have been read already"
fi
lost=$("$PY" load_real.py paths | remote "cd $R/adni && while read -r f; do [ -e \"\$f\" ] || echo \"\$f\"; done")
[ -z "$lost" ] || refuse "not on the cluster: $lost"
for pair in $(grep -oE 'stage[0-9]+/[A-Za-z_0-9]+\.(py|npz):[0-9a-f]{12}' job.sh); do
    [ "$(remote "sha256sum $R/${pair%%:*}" | cut -c1-12)" = "${pair##*:}" ] || refuse "${pair%%:*} on the cluster is not the checked ${pair##*:}"
done
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai does not answer: $(tail -n 1 <<< "$jobs")"
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then refuse "runai is not logged in"; fi
if grep -q "$NAME" <<< "$jobs"; then refuse "a job called $NAME exists"; fi
cmd="cd $REPO && ${set_go}bash $D/$N/job.sh $STEP >> $D/adni/logs/$N.log 2>&1"
submit="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
--exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
--cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "every input and every shared script is there"
if [ "$GO" != go ]; then
    echo "DRY RUN: nothing copied or submitted. It would run:"
    echo "$submit"
    exit 0
fi
if [ "$STEP" = checks ]; then
    remote "mkdir -p $R/$N $R/adni/logs"
    scp -q -o BatchMode=yes $FILES "$HOST:$R/$N/"
    [ "$(remote "cd $R/$N && sha256sum $FILES | awk '{print \$1}'")" = "$here" ] || refuse "the copies differ"
fi
remote "$submit"
echo "$(date '+%F %T') submitted $NAME"
setsid nohup bash -c "$(cat wait.sh)" wait.sh "$PWD" "$STEP" > "wait_$STEP.log" 2>&1 < /dev/null &
echo "wait.sh is watching (process $!); see wait_$STEP.log"
