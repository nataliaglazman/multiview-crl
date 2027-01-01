#!/bin/bash
# Stage 391's watcher: submits the ONE CPU job once, waits, brings back group results.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1; source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
LOG=$R/adni/logs/stage391.log NAME=burden-s391
sha256sum -c --quiet rules.sha256 || { say "the rules changed"; exit 1; }
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage391 -o -e $R/adni/stage391 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage391" || exit 1
    for f in RULES.md mem391.py job391.sh; do
        scp -q -o BatchMode=yes $f $HOST:$R/stage391/$f && [ "$(remote "sha256sum $R/stage391/$f" | cut -c1-64)" = "$(sha256sum $f | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage391/job391.sh >> $D/adni/logs/stage391.log 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME"
fi
last=
for ((n = 0; n < 480; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | cut -c1-250)
    case "$last" in *"JOB DONE"*) say "$last"; break ;; *"JOB FAILED"*) say "$last"; exit 1 ;; esac
    sleep 30
done
[[ "$last" == *"JOB DONE"* ]] || { say "no end after four hours"; exit 1; }
remote "cd $R/adni/stage391 && grep -aqE '[0-9]{3}_S_[0-9]{3,5}' *.json *.txt logs/*.log" && { say "a file looks as if it held a subject ID: not copied"; exit 1; }
mkdir -p out && scp -q -o BatchMode=yes "$HOST:$R/adni/stage391/{memorise,read,recount,rule}.json" "$HOST:$R/adni/stage391/rule.txt" "$HOST:$LOG" out/ && say "WATCHER DONE"
