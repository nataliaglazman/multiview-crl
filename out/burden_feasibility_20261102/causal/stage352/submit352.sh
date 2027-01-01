#!/bin/bash
# Stage 352, part 2: submits the 4 training jobs (16 regions, seed 42, one copy; the owner's yes: NOTES.md), then starts wait352.sh.   DRY=1: checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
remote() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
FILES="regions352.py curve352.py job_train352.sh one352.py job_score352.sh"
grep -qxF "CHECKED$(for f in $FILES; do printf ' %s %s' $f "$(sha $f)"; done)" gates/checks.txt || refuse "gates/checks.txt has no line for these files"
grep -q "^MOCK TRAIN 352 PASSES" gates/mock_train.txt && grep -q "^exit 0" gates/rehearsal.txt || refuse "a test has not passed"
theirs=$(remote "ls -d $R/adni/runs/*_F16_*aerecon* $R/adni/stage352/DONE_* $R/adni/stage352/exports 2> /dev/null; true")
[ -z "$theirs" ] || refuse "runs exist already: $theirs"
# every input the scoring job names by checksum, looked at before anything is trained
bad=$(grep '^check ' job_score352.sh | grep -v stage352/ | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done")
[ -z "$bad" ] || refuse "not the checked files on the cluster: $bad"
for g in $(seq -w 0 15); do need="${need:-} stage330/curves/F16_g${g}_s42.json runs/adni_n4_192_F16_g${g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42/report.json"; done
bad=$(remote "cd $R/adni; for f in $need; do test -s \$f || echo \$f; done")
[ -z "$bad" ] || refuse "missing partners: $bad"
free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "$free" -ge 300 ] || refuse "only $free GB free on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs"
grep -q Workload <<< "$jobs" || refuse "runai's list did not come back"
grep -qE 'burden-s352-(0|score)' <<< "$jobs" && refuse "a burden-s352 job exists"
echo "checks passed ($free GB free)"
[ "${DRY:-0}" = 1 ] && exit 0
for f in $FILES; do
    ssh -o BatchMode=yes "$HOST" "mkdir -p $R/stage352 && cat > $R/stage352/$f.new" < "$f"
    [ "$(remote "sha256sum $R/stage352/$f.new" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
    remote "mv $R/stage352/$f.new $R/stage352/$f"
done
for j in 0 1 2 3; do
    regions=$(printf 'g%02d ' $(seq $((4 * j)) $((4 * j + 3))))
    cmd="cd $REPO && bash $D/stage352/job_train352.sh 42 $regions >> $D/adni/logs/stage352_0$j.log 2>&1"
    remote "runai training standard submit burden-s352-0$j --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --exclude-node h1 --exclude-node h2 --exclude-node h3 \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 50 \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" || refuse "burden-s352-0$j was not accepted"
    echo "$(date '+%F %T') submitted burden-s352-0$j, regions $regions" | tee -a submitted.txt
done
setsid nohup bash -c "$(cat wait352.sh)" $PWD/wait352.sh > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
