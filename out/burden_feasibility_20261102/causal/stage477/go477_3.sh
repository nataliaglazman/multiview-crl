#!/bin/bash
# Stage 477, the two reading jobs, each sent ONCE (Natalia, 30 Dec 18:30 GMT: "Run all four": "the processor jobs that read them").   bash go477_3.sh passed     DRY=1 in front: checks only
# 1. When C1 has ended well: burden-s477-look reads C1's last step only and writes GO_C or STOP_C here, which go477_2.sh obeys. 2. When go477_2.sh says that every run ended well: burden-s477-read. Only files of group numbers come back.
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock_3; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
grep -q '"Run all four"' NOTES.md && sha256sum -c --quiet frozen_3.sha256 && grep -qF "$(sha256sum RULES.md)" written_at.txt && grep -qF "$(sha256sum words477.py)" written_at.txt || { say "no approval, or a frozen file changed"; exit 1; }
cmd() { echo "runai training standard submit burden-s477-$1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --exclude-node dgxa100-c --backoff-limit 5 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage477/job_read477.sh $2 >> $R/adni/logs/stage477_$1.log 2>&1\""; }
[ -n "${DRY:-}" ] && { say "would send: $(cmd look look)"; say "then: $(cmd read all)"; exit 0; }
if ! [ -e sent_files_3 ]; then
    [ "$(remote "test -e $R/stage477/read477.py && echo there || echo none" < /dev/null)" = none ] || { say "read477.py is there already, or the cluster does not answer"; exit 1; }
    scp -q -o BatchMode=yes read477.py recount477.py job_read477.sh frozen_3.sha256 "$HOST:$R/stage477/" < /dev/null && remote "cd $R/stage477 && sha256sum -c --quiet frozen_3.sha256" < /dev/null && touch sent_files_3 || { say "not copied whole"; exit 1; }
    say "files copied and checked"
fi
send() {   # NAME WHAT
    grep -qxF "burden-s477-$1" submitted.txt && return 0
    [ "$(remote "test -e $R/adni/logs/stage477_$1.log && echo there || echo none" < /dev/null)" = none ] || { say "a log of $1 exists or the cluster does not answer: not sent"; exit 1; }
    echo "burden-s477-$1" >> submitted.txt
    out=$(remote "$(cmd "$1" "$2")" 2>&1 < /dev/null) || { say "Run:ai refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    say "sent $1"
}
ended() {   # LOG HOURS: waits for its last line, leaves it in $last
    for ((n = 0; n < $2 * 120; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-300)
        case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; return 0 ;; esac
        sleep 30
    done
    say "no end of $1 after $2 h"; exit 1
}
fetch() { mkdir -p back; remote "! cat $* | grep -aqE '[0-9]{3}_S_[0-9]{3,5}'" < /dev/null && for f in "$@"; do scp -q -o BatchMode=yes "$HOST:$f" back/ < /dev/null; done || say "an ID in a file, or no answer: nothing brought back"; }
if [ ! -e GO_C ] && [ ! -e STOP_C ]; then
    ended stage477_C1.log 6; [[ "$last" == *"JOB DONE"* ]] || { say "C1 did not end well: look at it by hand"; exit 1; }
    send look look; ended stage477_look.log 3; [[ "$last" == *"JOB DONE"* ]] || exit 1
    fetch "$R/adni/stage477/look.txt" "$R/adni/logs/stage477_look.log"
    case "$(tail -n 1 back/look.txt)" in "GO ON") touch GO_C ;; STOP) touch STOP_C ;; *) say "no word in look.txt"; exit 1 ;; esac
    say "$(tr '\n' ' ' < back/look.txt)"
fi
until grep -q 'WATCHER DONE' watch_2.log; do pgrep -f "bash go477_2.sh passed" > /dev/null || { sleep 5; grep -q 'WATCHER DONE' watch_2.log || { say "the training watcher is not running"; exit 1; }; }; sleep 60; done
say "$(grep 'WATCHER DONE' watch_2.log | cut -c1-200)"; grep -q 'every run ended well: yes' watch_2.log || exit 1
send read all; ended stage477_read.log 8
[[ "$last" == *"JOB DONE"* ]] && fetch "$R/adni/stage477/result.txt" "$R/adni/stage477/result.json" "$R/adni/stage477/logs/recount.log" "$R/adni/logs/stage477_read.log" || fetch "$R/adni/logs/stage477_read.log"
say "WATCHER DONE"
