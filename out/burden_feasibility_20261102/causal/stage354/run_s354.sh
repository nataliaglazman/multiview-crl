#!/bin/bash
# Stage 354: copies the checked code to the cluster, submits ONE CPU job (burden-s354-score, covered by the user's request of 26 December 2026, NOTES.md), waits for it, copies the
# group results back (each checked for subject IDs) and shows the rule. It can be started again; nothing is submitted twice.
#   setsid nohup bash -c "$(cat run_s354.sh)" > wait.log 2>&1 < /dev/null &          DRY=1: the checks only
set -uo pipefail
cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage354 || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102 JOB=burden-s354-score
R=$REPO/$D POLL=${S354_POLL:-60}
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "REFUSED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
grep -q '^TRIAL DONE' trial354.log && [ split354.py -ot trial354.log ] && [ recount354.py -ot trial354.log ] || refuse "the code has no passed trial"
for f in split354.py recount354.py; do grep -q "^check .D/stage354/$f $(sha $f)$" job_s354.sh || refuse "the job names another $f"; done
bash -n job_s354.sh || refuse "the job does not parse"
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) || refuse "runai: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
say "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
if grep -q "$JOB" <<< "$jobs"; then
    say "$JOB exists already"
else
    remote "mkdir -p $R/stage354 $R/adni/logs" < /dev/null
    for f in split354.py recount354.py job_s354.sh; do
        remote "cat > $R/stage354/$f" < "$f"
        [ "$(remote "sha256sum $R/stage354/$f" < /dev/null | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
    done
    remote "runai training standard submit $JOB --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage354/job_s354.sh >> $D/adni/logs/stage354_score.log 2>&1\"" < /dev/null || refuse "the job was not accepted"
    say "submitted $JOB"
fi
old=
while true; do
    now=$(remote "cd $R/adni; echo \"parts \$(ls stage354/parts 2> /dev/null | grep -c npz) of 28; \$(tail -n 1 logs/stage354_score.log 2> /dev/null | cut -c1-300)\"" < /dev/null) || { sleep "$POLL"; continue; }
    if [ "$now" != "$old" ]; then say "$now"; old=$now; fi
    case "$now" in *"SPLIT DONE"*) break ;; *"SPLIT FAILED"*) exit 1 ;; esac
    sleep "$POLL"
done
mkdir -p out/logs
for f in $(remote "cd $R/adni && ls stage354/result.json stage354/rule.txt stage354/logs/*.log logs/stage354_score.log" < /dev/null); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    case "$f" in *.log) to=out/logs/ ;; *) to=out/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
cat out/rule.txt out/logs/recount.log
