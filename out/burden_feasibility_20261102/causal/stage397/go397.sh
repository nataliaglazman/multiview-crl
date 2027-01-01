#!/bin/bash
# Submits stage 397's ONE CPU job once, waits for its last line, brings back result.json and the log (group results only).   bash go397.sh passed
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock; flock -n 9 || exit 1
sha256sum -c --quiet rules.sha256 && sha256sum -c --quiet sent.sha256 || { say "a frozen file changed"; exit 1; }
python3 -c "import json,sys; sys.exit(not json.load(open('worlds.json'))['passes'])" || { say "the made-up checks did not pass"; exit 1; }
NAME=burden-s397-pairs LOG=$R/adni/logs/stage397.log
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage397 -o -e $R/adni/stage397 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer"; exit 1; }
    for ((n = 0; n < 720; n++)); do  # twelve hours: only Natalia can renew the login
        jobs=$(remote "runai training standard list --project nglazman 2>&1"); grep -q Workload <<< "$jobs" && break
        [ "$n" = 0 ] && say "Run:ai's login has expired: waiting for a new one, nothing sent yet"
        sleep 60
    done
    grep -q Workload <<< "$jobs" || { say "no Run:ai login for twelve hours: nothing sent"; exit 1; }
    grep -q $NAME <<< "$jobs" && { say "the name is taken"; exit 1; }
    remote "mkdir $R/stage397 $R/adni/stage397" && scp -q -o BatchMode=yes $(awk '{print $2}' sent.sha256) sent.sha256 $HOST:$R/stage397/ && remote "cd $R/stage397 && sha256sum -c --quiet sent.sha256" || { say "not copied whole"; exit 1; }
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 5 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"bash $R/stage397/job397.sh >> $LOG 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME"
fi
for ((n = 0; n < 1440; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | tr -d '\000' | cut -c1-250)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
    sleep 20
done
remote "! grep -aqE '[0-9]{3}_S_[0-9]{3,5}' $LOG" && mkdir -p back && scp -q -o BatchMode=yes "$HOST:$LOG" back/
remote "! grep -aqE '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage397/result.json" && scp -q -o BatchMode=yes "$HOST:$R/adni/stage397/result.json" back/
say "WATCHER DONE"
