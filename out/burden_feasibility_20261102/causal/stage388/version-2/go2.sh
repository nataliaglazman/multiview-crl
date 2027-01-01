#!/bin/bash
# Submits stage 388's second version ONCE, waits for its last line, brings back out.json and the log. Start only after "safety test passed":  bash go2.sh passed
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock; flock -n 9 || exit 1
sha256sum -c --quiet rules2.sha256 && sha256sum -c --quiet sent2.sha256 || { say "a frozen file changed"; exit 1; }
ONE="$NO_H --cpu-core-request 1 --cpu-core-limit 1 --cpu-memory-request 16G --cpu-memory-limit 32G" NAME=burden-s388-v2 LOG=$R/adni/logs/stage388v2.log
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage388/version-2 -o -e $R/adni/stage388v2 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer"; exit 1; }
    remote "mkdir $R/stage388/version-2 $R/adni/stage388v2" && scp -q -o BatchMode=yes RULES-2.md check2.py load2.py files388.json job2.sh sent2.sha256 $HOST:$R/stage388/version-2/ && remote "cd $R/stage388/version-2 && sha256sum -c --quiet sent2.sha256" || { say "not copied whole"; exit 1; }
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $ONE --backoff-limit 5 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"bash $R/stage388/version-2/job2.sh >> $LOG 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME"
fi
for ((n = 0; n < 360; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | tr -d '\000' | cut -c1-250)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
    sleep 20
done
remote "! grep -qE '[0-9]{3}_S_[0-9]{3,5}' $LOG $R/adni/stage388v2/out.json" && scp -q -o BatchMode=yes "$HOST:$R/adni/stage388v2/out.json" "$HOST:$LOG" .
say "WATCHER DONE"
