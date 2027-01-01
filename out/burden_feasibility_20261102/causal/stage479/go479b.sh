#!/bin/bash
# Stage 479 once more, with check E2 corrected: the first export stopped at that check after 16 seconds (NOTES.md). Needs Natalia's own yes for sending the export again, written in NOTES.md as "- **Approved again".   bash go479b.sh passed     DRY=1 in front: checks only
# burden-s479-export2 (one V100, at most 60 minutes over all its starts, the first one counts); if it ends well, burden-s479-score (no card, approved 18:30 GMT). Only files of group numbers come back.
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
grep -q '"Run all four"' NOTES.md && grep -q '^- \*\*Frozen' NOTES.md && { [ -n "${DRY:-}" ] || grep -q '^- \*\*Approved again' NOTES.md; } && sha256sum -c --quiet frozen.sha256 && grep -qF "$(sha256sum RULES.md)" written_at.txt && grep -qF "$(sha256sum words479.py)" written_at.txt || { say "no approval, not frozen, or a frozen file changed"; exit 1; }
cmd() { echo "runai training standard submit burden-s479-$1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $2 --backoff-limit $3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage479/job_${1%2}479.sh >> $R/adni/logs/stage479_$1.log 2>&1\""; }
[ -n "${DRY:-}" ] && { say "would send: $(cmd export2 "$GPU" 20)"; say "then: $(cmd score "$CPU --exclude-node dgxa100-c" 5)"; exit 0; }
touch submitted.txt
if ! [ -e sent_files_b ]; then
    [ "$(remote "test -e $R/adni/stage479/DONE_export -o -e $R/stage479/export479_first.py && echo there || echo none" < /dev/null)" = none ] || { say "the export has run or was changed before, or the cluster does not answer"; exit 1; }
    remote "mv $R/stage479/export479.py $R/stage479/export479_first.py && mv $R/stage479/frozen.sha256 $R/stage479/frozen_first.sha256" < /dev/null && scp -q -o BatchMode=yes export479.py frozen.sha256 "$HOST:$R/stage479/" < /dev/null && remote "cd $R/stage479 && sha256sum -c --quiet frozen.sha256" < /dev/null && touch sent_files_b || { say "not copied whole"; exit 1; }
    say "the corrected program is copied and checked"
fi
run() {   # NAME RESOURCES STARTS HOURS: sends it once, waits for its last line
    if ! grep -qxF "burden-s479-$1" submitted.txt; then
        [ "$(remote "test -e $R/adni/logs/stage479_$1.log && echo there || echo none" < /dev/null)" = none ] || { say "a log of $1 exists or the cluster does not answer: not sent"; exit 1; }
        echo "burden-s479-$1" >> submitted.txt
        out=$(remote "$(cmd "$1" "$2" "$3")" 2>&1 < /dev/null) || { say "Run:ai refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
        say "sent $1"
    fi
    for ((n = 0; n < $4 * 120; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/stage479_$1.log 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-300)
        case "$last" in *"JOB DONE"* | *"JOB FAILED"*) say "$last"; break ;; esac
        sleep 30
    done
    fetch "$R/adni/logs/stage479_$1.log"
    [[ "$last" == *"JOB DONE"* ]] || { say "$1 did not end well"; exit 1; }
}
fetch() { mkdir -p back; remote "! cat $* | grep -aqE '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}'" < /dev/null && for f in "$@"; do scp -q -o BatchMode=yes "$HOST:$f" back/ < /dev/null; done || say "an ID in a file, or no answer: nothing brought back"; }
O=$R/adni/stage479
run export2 "$GPU" 20 12; fetch "$O/report.json" "$O/logs/export.log"
run score "$CPU --exclude-node dgxa100-c" 5 12
fetch "$O/answer.txt" "$O/answer.json" "$O/rule.txt" "$O/bias.txt" "$O/bias.json" "$O/result.json" "$O/measures.csv" "$O/logs/recount.log" "$O/logs/recount_changes.log" "$O/logs/recount_bias.log"
say "WATCHER DONE"
