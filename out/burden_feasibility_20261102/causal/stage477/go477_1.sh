#!/bin/bash
# Sends stage 477's first job ONCE, the check of the tasks' targets without a graphics card (Natalia, 30 Dec 18:30 GMT: "Run all four"), waits for its last line, brings back group results.   bash go477_1.sh passed     DRY=1 in front: checks only
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock_1; flock -n 9 || exit 1
grep -q '"Run all four"' NOTES.md && sha256sum -c --quiet frozen_1.sha256 && grep -qF "$(sha256sum RULES.md)" written_at.txt && grep -qF "$(sha256sum words477.py)" written_at.txt || { say "no approval, or a frozen file changed"; exit 1; }
NEED="$CPU --exclude-node dgxa100-c" NAME=burden-s477-asked LOG=$R/adni/logs/stage477_asked.log
cmd="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $NEED --backoff-limit 5 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage477/job_asked477.sh >> $LOG 2>&1\""
[ -n "${DRY:-}" ] && { say "would submit: $cmd"; exit 0; }
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage477 -o -e $R/adni/stage477 -o -e $LOG && echo there || echo none" < /dev/null)" = none ] || { say "the cluster folder exists or does not answer"; exit 1; }
    remote "mkdir $R/stage477 $R/adni/stage477" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' frozen_1.sha256) frozen_1.sha256 "$HOST:$R/stage477/" < /dev/null && remote "cd $R/stage477 && sha256sum -c --quiet frozen_1.sha256" < /dev/null || { say "not copied whole"; exit 1; }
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
remote "! cat $LOG $R/adni/stage477/asked.* | grep -qE '[0-9]{3}_S_[0-9]{3,5}'" < /dev/null && scp -q -o BatchMode=yes "$HOST:$R/adni/stage477/asked.*" "$HOST:$LOG" back/ < /dev/null
say "WATCHER DONE"
