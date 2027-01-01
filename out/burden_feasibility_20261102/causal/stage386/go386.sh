#!/bin/bash
# Stage 386's watcher: submits the ONE CPU job once, waits for its last line, brings back group results. NOT RUN until Natalia approves the job.   bash go386.sh APPROVED
set -uo pipefail
[ "${1:-}" = APPROVED ] && [ $# = 1 ] || { echo "needs Natalia's approval of the job, then: bash go386.sh APPROVED"; exit 1; }
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1; source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
LOG=$R/adni/logs/stage386.log NAME=burden-s386
sha256sum -c --quiet rules.sha256.here || { say "the rules changed"; exit 1; }
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage386 -o -e $R/adni/stage386 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage386" || exit 1
    for f in RULES.md ways386.py combine386.py recount386.py measures371.json saved386.json job386.sh; do
        scp -q -o BatchMode=yes $f $HOST:$R/stage386/$f && [ "$(remote "sha256sum $R/stage386/$f" | cut -c1-64)" = "$(sha256sum $f | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage386/job386.sh >> $D/adni/logs/stage386.log 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME"
fi
for ((n = 0; n < 720; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | cut -c1-250)
    case "$last" in *"JOB DONE"*) say "$last"; break ;; *"JOB FAILED"*) say "$last"; exit 1 ;; esac
    sleep 30
done
[[ "$last" == *"JOB DONE"* ]] || { say "no end after six hours"; exit 1; }
remote "cd $R/adni/stage386 && grep -aqE '[0-9]{3}_S_[0-9]{3,5}' *.json *.txt logs/*.log" && { say "a file looks as if it held a subject ID: not copied"; exit 1; }
mkdir -p out && scp -q -o BatchMode=yes "$HOST:$R/adni/stage386/{gate,choice,where,result,recount}.json" "$HOST:$R/adni/stage386/{rule.txt,choice.sha256}" "$HOST:$LOG" out/ && say "WATCHER DONE"
