#!/bin/bash
# Stage 380's watcher, started from memory: setsid nohup bash -c "$(cat go380.sh)" go380.sh >> watcher.log 2>&1 &
# Submits the ONE CPU job once (tries again only while Run:ai refuses the login), waits for the job's own last line, brings back group results.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage380
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet rules.sha256 || { say "the frozen rules changed"; exit 1; }
sha256sum -c --quiet tested.sha256 || { say "a file changed after the rehearsal"; exit 1; }
[ "$(sed -n '/^## Rules/,/^RULES END/p' NOTES.md | sha256sum)" = "$(sha256sum < rules_frozen.md)" ] || { say "NOTES.md holds other rules"; exit 1; }
LOG=$R/adni/logs/stage380_score.log NAME=burden-s380-score
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    for ((n = 0; n < 720; n++)); do
        jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" && break
        ((n % 30)) || say "Run:ai does not answer (login expired?): $(tail -n 1 <<< "$jobs" | cut -c1-160)"
        sleep 60
    done
    grep -q Workload <<< "$jobs" || { say "Run:ai did not answer for twelve hours: nothing submitted"; exit 1; }
    grep -q "$NAME " <<< "$jobs" && { say "$NAME exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/stage380 -o -e $R/adni/stage380 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage380 $R/adni/stage380" || exit 1
    for f in rest380.py refit380.py lists380.json job380.sh rules_frozen.md; do
        scp -q -o BatchMode=yes $f $HOST:$R/stage380/$f && [ "$(remote "sha256sum $R/stage380/$f" | cut -c1-64)" = "$(sha256sum $f | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage380/job380.sh >> $D/adni/logs/stage380_score.log 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME: $(tail -n 1 <<< "$out" | cut -c1-160)"
fi
for ((n = 0; n < 1440; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | tr -d '\000' | cut -c1-250)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
    sleep 30
done
case "$last" in *"JOB DONE"* | *"JOB FAILED"*) ;; *) say "no end after twelve hours"; exit 1 ;; esac
mkdir -p back
for f in stage380/{result,checks_first,checks,again}.json stage380/rule.txt logs/stage380_score.log; do
    n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" back/ || say "not copied: $f ($n)"
done
say "WATCHER DONE"
