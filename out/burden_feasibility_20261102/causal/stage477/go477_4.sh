#!/bin/bash
# Stage 477, the job for two described items (the 253 measures; the readings after NP), sent ONCE after every run has ended well (Natalia, 30 Dec 18:30 GMT: "Run all four": "the processor jobs that read them").   bash go477_4.sh passed     DRY=1 in front: checks only
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock_4; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
grep -q '"Run all four"' NOTES.md && sha256sum -c --quiet frozen_4.sha256 && sha256sum -c --quiet frozen_3.sha256 && grep -qF "$(sha256sum RULES.md)" written_at.txt || { say "no approval, or a frozen file changed"; exit 1; }
LOG=$R/adni/logs/stage477_more.log
cmd="runai training standard submit burden-s477-more --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --exclude-node dgxa100-c --backoff-limit 5 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage477/job_more477.sh >> $LOG 2>&1\""
[ -n "${DRY:-}" ] && { say "would send, after all runs: $cmd"; exit 0; }
until grep -q 'WATCHER DONE' watch_2.log; do pgrep -f "bash go477_2.sh passed" > /dev/null || { sleep 5; grep -q 'WATCHER DONE' watch_2.log || { say "the training watcher is not running"; exit 1; }; }; sleep 60; done
grep -q 'every run ended well: yes' watch_2.log || { say "not every run ended well"; exit 1; }
if ! grep -qxF burden-s477-more submitted.txt; then
    [ "$(remote "test -e $R/stage477/more477.py -o -e $LOG && echo there || echo none" < /dev/null)" = none ] || { say "it is there already, or the cluster does not answer"; exit 1; }
    scp -q -o BatchMode=yes more477.py styleout418.py style420.py job_more477.sh frozen_4.sha256 "$HOST:$R/stage477/" < /dev/null && remote "cd $R/stage477 && sha256sum -c --quiet frozen_4.sha256" < /dev/null || { say "not copied whole"; exit 1; }
    echo burden-s477-more >> submitted.txt
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    say "sent more"
fi
for ((n = 0; n < 960; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-300)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
    sleep 30
done
mkdir -p back
remote "! cat $LOG $R/adni/stage477/more.* | grep -aqE '[0-9]{3}_S_[0-9]{3,5}'" < /dev/null && for f in "$R/adni/stage477/more.txt" "$R/adni/stage477/more.json" "$LOG"; do scp -q -o BatchMode=yes "$HOST:$f" back/ < /dev/null; done
say "WATCHER DONE"
