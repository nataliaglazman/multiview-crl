#!/bin/bash
# Sends stage 480's one job ONCE (Natalia, 30 Dec 18:30 GMT: "Run all four"), waits for its last line, brings back group results.   bash go480.sh passed     DRY=1 in front: checks only
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock; flock -n 9 || exit 1
grep -q '"Run all four"' NOTES.md && sha256sum -c --quiet sent.sha256 && grep -qF "$(sha256sum RULES.md)" written_at.txt && grep -qF "$(sha256sum words480.py)" written_at.txt || { say "no approval, or a frozen file changed"; exit 1; }
NEED="$NO_H --exclude-node dgxa100-c --cpu-core-request 8 --cpu-core-limit 10 --cpu-memory-request 32G --cpu-memory-limit 64G" NAME=burden-s480-shares LOG=$R/adni/logs/stage480.log
cmd="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $NEED --backoff-limit 5 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"bash $R/stage480/job480.sh >> $LOG 2>&1\""
[ -n "${DRY:-}" ] && { say "would submit: $cmd"; exit 0; }
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage480 -o -e $R/adni/stage480 -o -e $LOG && echo there || echo none" < /dev/null)" = none ] || { say "the cluster folder exists or does not answer"; exit 1; }
    remote "mkdir $R/stage480 $R/adni/stage480" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' sent.sha256) sent.sha256 "$HOST:$R/stage480/" < /dev/null && remote "cd $R/stage480 && sha256sum -c --quiet sent.sha256" < /dev/null || { say "not copied whole"; exit 1; }
    echo $NAME >> submitted.txt
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    say "submitted $NAME"
fi
for ((n = 0; n < 1080; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-250)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
    sleep 20
done
mkdir -p back
remote "! cat $LOG $R/adni/stage480/result.* $R/adni/stage480/logs/*.log | grep -qE '[0-9]{3}_S_[0-9]{3,5}'" < /dev/null && scp -q -o BatchMode=yes "$HOST:$R/adni/stage480/result.*" "$HOST:$R/adni/stage480/logs/compare.log" "$HOST:$LOG" back/ < /dev/null
say "WATCHER DONE"
