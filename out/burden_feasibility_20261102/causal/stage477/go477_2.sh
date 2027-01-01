#!/bin/bash
# Stage 477, the training runs (Natalia, 30 Dec 18:30 GMT: "Run all four": at most ten runs, 12 GPU hours). Start only when step 1's numbers stand in NOTES.md:   bash go477_2.sh passed     DRY=1 in front: checks only
# Order: seed 1 of A, C, D and B, then the other seeds of A and B; C's seeds 2 and 3 only when the file GO_C is there (read477.py's early look at C1 says GO ON). Each run is sent once.
# Hours: a run is sent only if the seconds used by the ended runs, 6,600 s for each run still going and 6,600 s for the new one stay within 43,200 s. A run whose pod is moved goes on from its last save.
set -uo pipefail
cd "$(dirname "$0")" || exit 1; [ "$*" = passed ] || { echo "not started: say passed"; exit 1; }
source ../stage368/resources.sh
S=$PWD LIMIT=6600 HOURS=43200
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock_2; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
grep -q '"Run all four"' NOTES.md && grep -q '^- \*\*Step 1, read' NOTES.md && sha256sum -c --quiet frozen_1.sha256 && sha256sum -c --quiet frozen_2.sha256 && grep -qF "$(sha256sum RULES.md)" written_at.txt || { say "no approval, step 1 is not written down, or a frozen file changed"; exit 1; }
c=no; grep -q '^CHECKS PASS' back/asked.txt && { grep -q '^C IS TRAINED' back/asked.txt && c=yes; } || { [ -n "${DRY:-}" ] || { say "step 1 has not passed"; exit 1; }; }
order="A1 $([ $c = yes ] && echo C1) D1 B1 A2 B2 A3 B3"
cmd() { echo "runai training standard submit burden-s477-${1,,} --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage477/job_train477.sh ${1:0:1} ${1:1:1} >> $D/adni/logs/stage477_$1.log 2>&1\""; }
[ -n "${DRY:-}" ] && { say "order: $order (then C2 C3 if GO_C); would send: $(cmd A1)"; exit 0; }
if ! [ -e sent_files_2 ]; then
    [ "$(remote "test -e $R/stage477/run477.py && echo there || echo none" < /dev/null)" = none ] || { say "run477.py is there already, or the cluster does not answer"; exit 1; }
    scp -q -o BatchMode=yes $(awk '{print $2}' frozen_2.sha256) frozen_2.sha256 "$HOST:$R/stage477/" < /dev/null && remote "cd $R/stage477 && sha256sum -c --quiet frozen_2.sha256 && sha256sum -c --quiet frozen_1.sha256" < /dev/null && touch sent_files_2 || { say "not copied whole"; exit 1; }
    say "files copied and checked"
fi
send() {
    grep -qxF "burden-s477-${1,,}" submitted.txt && return 0
    [ "$(remote "test -e $R/adni/logs/stage477_$1.log && echo there || echo none" < /dev/null)" = none ] || { say "a log of $1 exists or the cluster does not answer: not sent"; return 1; }
    echo "burden-s477-${1,,}" >> submitted.txt
    out=$(remote "$(cmd "$1")" 2>&1 < /dev/null) || { say "Run:ai refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"; return 1; }
    say "sent $1"
}
declare -A ended; good=1
while :; do
    all=$order; [ $c = yes ] && [ -e GO_C ] && all="$order C2 C3"
    going=0 used=0 left=""
    for j in $all; do
        if grep -qxF "burden-s477-${j,,}" submitted.txt; then
            if [ -z "${ended[$j]:-}" ]; then
                last=$(remote "tail -n 1 $R/adni/logs/stage477_$j.log 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-300)
                case "$last" in *"JOB DONE"* | *"JOB FAILED"*) s=$(remote "cat $R/adni/stage477/seconds_$j" < /dev/null); [[ "$s" =~ ^[0-9]+$ ]] && { ended[$j]=$s; say "$last"; [[ "$last" == *"JOB DONE"* ]] || good=0; } ;; esac
            fi
            if [ -n "${ended[$j]:-}" ]; then used=$((used + ended[$j])); else going=$((going + 1)); fi
        else left="$left $j"; fi
    done
    for j in $left; do
        [ $((used + (going + 1) * LIMIT)) -le $HOURS ] || break
        send "$j" || { good=0; break; }
        going=$((going + 1))
    done
    echo "used $used s, going $going, waiting:$left" > state_2.txt
    if [ $going = 0 ] && [ -z "$left" ]; then
        { [ $c = no ] || [ -e GO_C ] || [ -e STOP_C ]; } && break
        [ -e said_waiting ] || { say "every run sent so far has ended; waiting for the early look at C1 (GO_C or STOP_C)"; touch said_waiting; }
    fi
    sleep 60
done
mkdir -p back/curves
for j in "${!ended[@]}"; do
    remote "! cat $R/adni/logs/stage477_$j.log $R/adni/stage477/curves/$j.json | grep -qE '[0-9]{3}_S_[0-9]{3,5}'" < /dev/null && scp -q -o BatchMode=yes "$HOST:$R/adni/stage477/curves/$j.json" "$HOST:$R/adni/logs/stage477_$j.log" back/curves/ < /dev/null
done
say "WATCHER DONE: $used s of graphics card in all; every run ended well: $([ $good = 1 ] && echo yes || echo NO)"
