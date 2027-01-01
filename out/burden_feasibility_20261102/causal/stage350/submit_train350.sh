#!/bin/bash
# Stage 350: submits the thirteen training runs as TWO V100 jobs, one run after another in each (the user's "Ok plan them and run them", 26 Dec 2026).
#   DRY=1 bash submit_train350.sh     checks only
set -euo pipefail
[ $# = 0 ] || { echo "REFUSED: takes no words; use DRY=1 in front"; exit 1; }
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D FILES="net350.py job_train.sh rules350.md"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "^CHECKED job_train.sh $(sha job_train.sh) net350.py $(sha net350.py) rules350.md $(sha rules350.md) " checks.txt || refuse "checks.txt is of other files"
[ "$(sed -n '/RULES START/,/RULES END/p' NOTES.md | sha256sum | cut -c1-12)" = "$(sha rules350.md)" ] || refuse "NOTES.md holds other rules"
while read -r f h; do [ "$(remote "sha256sum $R/$f" | cut -c1-12)" = "$h" ] || refuse "the cluster's $f is not $h"; done <<'L'
stage267/warm.py cee2a4d38d02
stage305/region305.py 502d51356a57
stage228/warm.py 9a37181e57fe
stage228/export228.py e39d2e2c8bc3
stage90/adni_width.py 04369a9e05ec
warm.py 69506dc92387
code_audit.py c969414df558
reference/flags.txt a23eea8a2191
L
old=adni_n4_96_codebatch_predict0_c32_20k_j3_aeenc_scanonly
remote "test -s $R/adni/logs/${old}_s42.log && test -s $R/adni/runs/${old}_s42/report.json && test ! -e $R/stage90/warm.py" || refuse "stage 288's run is not there, or stage90/ holds a warm.py"
there=$(remote "ls -d $R/stage350 $R/adni/stage350 $R/adni/runs/${old}_s{3,4,5,6,7,8,9,10,11,12,13,14,15} 2> /dev/null || true")
[ -z "$there" ] || refuse "already on the cluster: $there"
free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "$free" -ge 500 ] || refuse "only $free GB free"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs"
grep -q Workload <<< "$jobs" || refuse "runai's list did not come back: $(tail -n 1 <<< "$jobs")"
grep -q 'burden-s350' <<< "$jobs" && refuse "a job of stage 350 exists"
echo "checks passed; $free GB free"
submit() { # JOB SEEDS
    local cmd="cd $REPO && bash $D/stage350/job_train.sh $1 $2 >> $D/adni/logs/stage350_$1.log 2>&1"
    local full="runai training standard submit burden-s350-$1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --exclude-node h1 --exclude-node h2 --exclude-node h3 --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    if [ "${DRY:-0}" = 1 ]; then echo "$full"; else remote "$full" && echo "$(date '+%F %T') submitted burden-s350-$1, seeds $2" | tee -a submitted.txt; fi
}
if [ "${DRY:-0}" != 1 ]; then
    remote "mkdir -p $R/stage350 $R/adni/stage350"
    for f in $FILES; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage350/$f"
        [ "$(remote "sha256sum $R/stage350/$f" | cut -c1-12)" = "$(sha "$f")" ] || refuse "$f was not copied whole"
    done
fi
submit a "3 4 5 6 7 8 9"
submit b "10 11 12 13 14 15"
