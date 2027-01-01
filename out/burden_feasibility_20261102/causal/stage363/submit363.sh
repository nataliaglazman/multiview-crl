#!/bin/bash
# Stage 363: puts the scorer and the job script on the cluster, checks every input is there, and submits ONE CPU job.
# Without "go" it stops before copying or submitting anything (a dry run). "go" only after the user's yes.
#   bash submit363.sh [go]
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
NAME=burden-s363 R=$REPO/$D FILES="scanner363.py job_scanner.sh"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
die() { echo "STOPPED: $*"; exit 1; }
of() { sha256sum "$1" | cut -c1-12; }
for f in scanner363.py; do grep -q "stage363/$f:$(of "$S/$f") " "$S/job_scanner.sh" || die "job_scanner.sh names another $f"; done
want=(adni/stage305/joined/{R,U}512_s{42,1,2}.npz adni/stage317/codes/P16_s0.npz adni/stage317/score.json adni/bank_n4_96/{train,val,test}_ids.npy adni/bank_n4_96/manifest.csv adni/stage105/anchors.csv
    adni/stage138/freesurfer.csv adni/stage156/work/inputs.npz adni/stage225/score.json adni/stage320/score.json adni/stage112b/{demographics,apoe}.csv
    adni/stage115/{mmse,upenn_plasma}.csv adni/stage146/tables/{adas,cdr,faq,moca,neurobat,tau_pet}.csv adni/stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv)
have=$(remote "cd $R && for f in ${want[*]}; do [ -s \$f ] && echo ok || echo \"missing \$f\"; done")
[ "$(grep -c '^ok$' <<< "$have")" = "${#want[@]}" ] || die "$(grep '^missing' <<< "$have" | head -5)"
echo "all ${#want[@]} inputs are on the cluster"
for pair in "adni/stage361/score.json:$S/../stage361/score.json" "adni/stage225/score.json:$S/../stage225/run/score.json" "adni/stage317/score.json:$S/../stage317/score.json" "adni/stage320/score.json:$S/../stage320/score.json"; do
    [ "$(remote "sha256sum $R/${pair%%:*}" | cut -c1-12)" = "$(of "${pair##*:}")" ] || die "${pair%%:*} differs from the one here"
done
for pair in $(grep -oE 'stage[0-9]+/[a-z_0-9]+\.(py|json):[0-9a-f]{12}' "$S/job_scanner.sh" | grep -vE '^stage363/|^stage361/score'); do
    [ "$(remote "sha256sum $R/${pair%%:*}" | cut -c1-12)" = "${pair##*:}" ] || die "${pair%%:*} on the cluster is not ${pair##*:}"
done
echo "the shared scripts and earlier reports there are the tested ones"
there=$(remote "ls -d $R/adni/logs/stage363*.log $R/adni/stage363 $R/stage363 2> /dev/null")
[ -z "$there" ] || die "stage 363 is already on the cluster: $there"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || die "runai does not answer: $(tail -n 1 <<< "$jobs")"
case "$jobs" in *"$NAME"*) die "$NAME is already listed" ;; esac
cmd="cd $REPO && bash $D/stage363/job_scanner.sh >> $D/adni/logs/stage363.log 2>&1"
submit="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
--exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 32G --cpu-memory-limit 64G \
--backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${1:-}" != go ]; then echo "DRY RUN, nothing copied or submitted. Would run:"; echo "$submit"; exit 0; fi
remote "mkdir -p $R/stage363" && (cd "$S" && scp -q -o BatchMode=yes $FILES "$HOST:$R/stage363/") || die "copy failed"
[ "$(remote "cd $R/stage363 && sha256sum $FILES" | awk '{print $1}')" = "$(cd "$S" && sha256sum $FILES | awk '{print $1}')" ] || die "the copies differ"
remote "$submit" && echo "$(date '+%F %T') submitted $NAME"
