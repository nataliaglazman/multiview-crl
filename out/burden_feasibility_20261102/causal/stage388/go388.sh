#!/bin/bash
# Stage 388's watcher: submits the ONE CPU job once, waits for its last line, brings back group results.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage388
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c rules.sha256 > /dev/null && sha256sum -c sent.sha256 > /dev/null || { say "a frozen file changed"; exit 1; }
LOG=$R/adni/logs/stage388.log NAME=burden-s388-lacks
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    jobs=$(remote "runai training standard list --project nglazman 2>&1"); grep -q Workload <<< "$jobs" || { say "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$NAME " <<< "$jobs" && { say "$NAME exists already"; exit 1; }
    [ "$(remote "test -e $R/stage388 -o -e $R/adni/stage388 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer"; exit 1; }
    remote "cd $R && sha256sum stage281/core281.py stage260/score260.py stage187/code_to_code.py panel_check.py | cut -c1-12 | tr '\n' ' '" > reader_there.txt
    [ "$(cat reader_there.txt)" = "f670bf5e227f 1b4d75bfdf3e 161ddf192cb7 92e7c6423f08 " ] || { say "the reader on the cluster differs: $(cat reader_there.txt)"; exit 1; }
    remote "mkdir $R/stage388 $R/adni/stage388" || exit 1
    scp -q -o BatchMode=yes lacks388.py worlds388.py files388.json job388.sh RULES.md sent.sha256 $HOST:$R/stage388/ || { say "not copied"; exit 1; }
    remote "cd $R/stage388 && sha256sum -c --quiet sent.sha256" || { say "not copied whole"; exit 1; }
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage388/job388.sh >> $D/adni/logs/stage388.log 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME"
fi
for ((n = 0; n < 480; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | tr -d '\000' | cut -c1-250)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
    sleep 30
done
mkdir -p back
for f in stage388/made.json stage388/result.json logs/stage388.log; do
    n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" back/ || say "not copied: $f ($n)"
done
say "WATCHER DONE"
