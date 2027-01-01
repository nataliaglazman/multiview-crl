#!/bin/bash
# Submits stage 395's job once, waits, and brings back the group averages of everybody once (row0.py).
set -uo pipefail
cd "$(dirname "$0")" || exit 1; source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock; flock -n 9 || exit 1
sha256sum -c --quiet rules.sha256 && sha256sum -c --quiet sent.sha256 || { say "a frozen file changed"; exit 1; }
NAME=burden-s395-uncut LOG=$R/adni/logs/stage395.log
ONE="$NO_H --cpu-core-request 1 --cpu-core-limit 1 --cpu-memory-request 24G --cpu-memory-limit 48G"
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage395 -o -e $R/adni/stage395 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer"; exit 1; }
    remote "ls $R/adni/stage384/local/gram_{Sf,Vf,Mf,Df}.npz $R/adni/stage384/local/people.npz > /dev/null && mkdir $R/stage395 $R/adni/stage395" && scp -q -o BatchMode=yes RULES.md score395.py job395.sh sent.sha256 $HOST:$R/stage395/ && remote "cd $R/stage395 && sha256sum -c --quiet sent.sha256" || { say "not copied whole"; exit 1; }
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $ONE --backoff-limit 5 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"bash $R/stage395/job395.sh >> $LOG 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME"
fi
for ((n = 0; n < 720; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | tr -d '\000' | cut -c1-250)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
    sleep 20
done
scp -q -o BatchMode=yes "$HOST:$LOG" .; cat stage395.log | cut -c1-200
say "WATCHER DONE"
