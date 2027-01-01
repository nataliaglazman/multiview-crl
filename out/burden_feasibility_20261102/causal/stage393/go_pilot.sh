#!/bin/bash
# Stage 393's watcher. Natalia approved the pilot on 28 Dec 2026 (RULES.md).   bash go_pilot.sh APPROVED       (after freezing the rules and make_jobs.py stage393 ready)
# Two V100 jobs (four networks, two networks), then one CPU job. Each is submitted once; nothing is submitted again after a failure.
set -uo pipefail
[ "${1:-}" = APPROVED ] && [ $# = 1 ] || { echo "needs Natalia's approval, then: bash go_pilot.sh APPROVED"; exit 1; }
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1; STAGE=$(basename "$S"); N=${STAGE#stage}
[[ "$STAGE" =~ ^stage[0-9]+$ ]] || { echo "not a stage folder"; exit 1; }
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet rules.sha256 || { say "the rules changed"; exit 1; }
send() {  # NAME LOG RESOURCES SCRIPT ARGS...
    local name=$1 log=$2 needs=$3 out; shift 3
    grep -qxF "$name" submitted.txt 2> /dev/null && { say "$name was already submitted"; return 0; }
    out=$(remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/$STAGE/$* >> $D/adni/logs/$log 2>&1\"" 2>&1) \
        || { say "could not submit $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; return 1; }
    echo "$name" >> submitted.txt; say "submitted $name"
}
ended() {  # LOG SECONDS
    local last
    while true; do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | cut -c1-250)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep "$2"
    done
}
if [ ! -s submitted.txt ]; then
    [ "$(remote "test -e $R/$STAGE -o -e $R/adni/$STAGE && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    (cd ready && sha256sum sides.py score_pilot.py beside_pilot.py recount393.py RULES.md job_train.sh job_score.sh) > sent.sha256
    [ "$(sha256sum ready/RULES.md | cut -c1-64)" = "$(cut -c1-64 rules.sha256)" ] || { say "ready/ holds other rules"; exit 1; }
    remote "mkdir $R/$STAGE" || exit 1
    while read -r sum f; do
        scp -q -o BatchMode=yes "ready/$f" "$HOST:$R/$STAGE/$f" < /dev/null && [ "$(remote "sha256sum $R/$STAGE/$f" < /dev/null | cut -c1-64)" = "$sum" ] || { say "$f was not copied whole"; exit 1; }
    done < sent.sha256
fi
send "burden-s$N-four" "${STAGE}_four.log" "$GPU" job_train.sh four usual:42 leftright:42 usual:1 leftright:1 || exit 1
send "burden-s$N-two" "${STAGE}_two.log" "$GPU" job_train.sh two usual:2 leftright:2 || exit 1
ended "${STAGE}_four.log" 120 || { say "nothing is scored"; exit 1; }
ended "${STAGE}_two.log" 120 || { say "nothing is scored"; exit 1; }
send "burden-s$N-score" "${STAGE}_score.log" "$CPU" job_score.sh || exit 1
ended "${STAGE}_score.log" 60 || exit 1
remote "cat $R/adni/$STAGE/rule.txt $R/adni/$STAGE/recount.txt" | tee result.txt     # group numbers only
grep -q "^RECOUNT AGREES" result.txt && say "WATCHER DONE"
