#!/bin/bash
# Stage 318: submits ONE CPU job (burden-s318, no training), then starts wait318.sh from memory. First checks that the tests ran on these
# files, that every file the job names is that file on the cluster, the login, and that no such job or folder exists.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage318/submit_s318.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "stage318/bias318.py $(sha bias318.py)$" job_s318.sh || refuse "the job does not name this bias318.py"
want="CHECKED"; for f in bias318.py job_s318.sh wait318.sh; do want="$want $f $(sha $f)"; done
grep -qxF "$want" checks.txt || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
list=$(grep -E '^check \$[AD]/' job_s318.sh | grep -v 'stage318/bias318.py' | sed -e 's,^check $D/,,' -e 's,^check $A/,adni/,')
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" <<< "$list")
[ -z "$bad" ] || refuse "not the named file on the cluster: $bad"
echo "$(wc -l <<< "$list") files on the cluster are the named ones"
need="stage304/bias/parts/best_both_R_0of6.npz stage304/bias/parts/two_T1_A_0of1.npz bank_n4_96/train_t1.npy stage105/anchors.csv stage138/freesurfer.csv
bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
missing=$(remote "cd $R/adni && for f in $(tr '\n' ' ' <<< "$need"); do test -e \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
[ -z "$(remote "ls -d $R/stage318 $R/adni/stage318 $R/adni/logs/stage318.log 2> /dev/null")" ] || refuse "stage 318 already exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s318' <<< "$jobs" && refuse "a burden-s318 job exists"
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage318 $R/adni/logs"
for f in bias318.py job_s318.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage318/$f"
    [ "$(remote "sha256sum $R/stage318/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage318/job_s318.sh >> $D/adni/logs/stage318.log 2>&1"
remote "runai training standard submit burden-s318 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s318"
setsid nohup bash -c "$(cat wait318.sh)" > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "watcher started (PID $(cat wait.pid), log wait.log)"
