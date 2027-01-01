#!/bin/bash
# Stage 441 (rules: RULES.md, RULES_ADD.md, frozen): waits until stage 438's eight codes exist and its own jobs have ended, writes down the codes' checksums, sends the ONE processor-only job once, brings back group results.
#   DRY=1 bash go441.sh     every check that can be made now, nothing copied or sent
#   bash go441.sh           goes on in the background (log: wait.log)
# Stage 438's files are only read. If one of its training runs fails, nothing is sent. The job's name is written into submitted.txt once the job is there and is never sent again, whatever becomes of it. While Run:ai or the
# cluster does not answer (an expired login), it waits. Started again after a stop, it goes on where it was.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=${S441_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage441}
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go441.sh")" go441.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 20; tail -n 5 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source "${S441_RESOURCES:-../stage368/resources.sh}"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
sha256sum -c rules.sha256 > /dev/null 2>&1 || halt "the rules changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null 2>&1 || halt "not rehearsed, or a file changed after the rehearsal"
NAME=burden-s441 LOG=$R/adni/logs/stage441.log O8=$R/adni/stage438 WAIT=${S441_WAIT:-300} LOOKS=${S441_LOOKS:-6000}
RUNS="T_a_s42 T_a_s1 T_b_s42 T_b_s1 AE_a_s42 AE_a_s1 AE_b_s42 AE_b_s1"
touch submitted.txt trying.txt
sent() { grep -qxF $NAME submitted.txt; }
look() { # one line a run: NAME yes|no yes|no LAST-WORD (its code is there, it is marked as done, how its log ends), then the reading job's line, then "seen"
    remote "for x in $RUNS; do c=no d=no; [ -s $O8/exports/\$x.npz ] && c=yes; [ -e $O8/DONE_\$x ] && d=yes; f=\${x,,}; f=$R/adni/logs/stage438_\${f/_s/_}.log
        l=\$(tail -n 1 \$f 2> /dev/null | tr -d '\\000' | grep -oE 'JOB (DONE|FAILED)' | tail -n 1 | tr ' ' _); echo \"\$x \$c \$d \${l:-open}\"; done
        l=\$(tail -n 1 $R/adni/logs/stage438_read.log 2> /dev/null | tr -d '\\000' | grep -oE 'JOB (DONE|FAILED)' | tail -n 1 | tr ' ' _); echo \"reading - - \${l:-open}\"; echo seen"
}
sums() { remote "cd $R && for x in $RUNS; do f=adni/stage438/exports/\$x.npz; echo \"\$f \$(sha256sum \$f | cut -c1-64)\"; done"; }
whole() { [ "$(grep -cE '^adni/stage438/exports/(T|AE)_[ab]_s(42|1)\.npz [0-9a-f]{64}$' <<< "$1")" = 8 ] && [ "$(awk '{print $2}' <<< "$1" | sort -u | wc -l)" = 8 ]; }
room() { local n; while n=$(df -BM --output=avail "$S" | tail -n 1 | tr -dc 0-9); [ "${n:-0}" -lt 1024 ]; do say "less than 1 GB free on this machine's disk: waiting"; sleep "$WAIT"; done; }
if ! sent; then
    said=""
    for ((n = 0; ; n++)); do
        [ $n -lt "$LOOKS" ] || halt "stage 438 has not ended in the time this script waits"
        seen=$(look 2> /dev/null)
        if [ "$(tail -n 1 <<< "$seen")" = seen ]; then
            seen=$(sed '$d' <<< "$seen"); now="codes there $(grep -c ' yes yes JOB_DONE$' <<< "$seen") of 8; stage 438's reading: $(awk '$1 == "reading" {print $4}' <<< "$seen")"
            [ "$now" = "$said" ] || { say "$now"; said=$now; }
            failed=$(awk '$1 != "reading" && $4 == "JOB_FAILED" {print $1}' <<< "$seen" | tr '\n' ' ')
            [ -z "$failed" ] || halt "stage 438's training failed: ${failed}- nothing is sent; Natalia decides"
            [ "$(grep -c ' yes yes JOB_DONE$' <<< "$seen")" = 8 ] && grep -qE '^reading - - JOB_(DONE|FAILED)$' <<< "$seen" && break
        elif [ "$said" != "no answer" ]; then say "the cluster does not answer: waiting"; said="no answer"; fi
        [ -z "${DRY:-}" ] || { say "DRY RUN PASSES: the job would wait now"; exit 0; }
        sleep "$WAIT"
    done
    until new=$(sums) && whole "$new"; do say "the checksums could not be taken: again"; [ -z "${DRY:-}" ] || exit 1; sleep "$WAIT"; done
    [ -z "${DRY:-}" ] || { say "DRY RUN PASSES: the job would be sent now"; exit 0; }
    room
    if [ -s exports.txt ]; then [ "$new" = "$(cat exports.txt)" ] || halt "the codes changed since their checksums were written down"
    else echo "$new" > exports.txt; date '+%F %T GMT, before any score' > exports_at.txt; say "checksums of the eight codes written down, before any score"; fi
    if ! [ -s copied.txt ]; then
        there=$(remote "test -e $R/stage441 -o -e $R/adni/stage441 -o -e $LOG && echo there || echo none"); [ "$there" = none ] || halt "the cluster has a stage 441 already, or does not answer; look before starting this again"
        remote "mkdir $R/stage441" || halt "no folder on the cluster"
        for f in RULES.md RULES_ADD.md mem441.py second441.py job441.sh fixed.txt exports.txt; do
            scp -q -o BatchMode=yes $f "$HOST:$R/stage441/$f" && [ "$(remote "sha256sum $R/stage441/$f" | cut -c1-64)" = "$(sha256sum $f | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        date '+%F %T' > copied.txt
    fi
    said=""
    until sent; do
        if jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" && there=$(remote "test -e $LOG && echo there || echo none") && [ -n "$there" ]; then
            if grep -q "$NAME " <<< "$jobs" || [ "$there" = there ]; then
                grep -qxF $NAME trying.txt || halt "$NAME exists on the cluster, or its log does, but this script never sent it"
                echo $NAME >> submitted.txt; say "$NAME is on the cluster: sent"; break
            fi
            echo $NAME >> trying.txt
            if out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage441/job441.sh >> $D/adni/logs/stage441.log 2>&1\"" 2>&1); then
                echo $NAME >> submitted.txt; say "submitted $NAME"; break
            fi
            say "not taken: $(tail -n 1 <<< "$out" | cut -c1-200)"
        elif [ -z "$said" ]; then said=1; say "Run:ai does not answer (login expired?): waiting; ssh to the cluster and log in again"; fi
        sleep "$WAIT"
    done
fi
[ -z "${DRY:-}" ] || { say "DRY RUN PASSES: the job was sent before"; exit 0; }
last=
for ((n = 0; n < ${S441_LONG:-2880}; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | tr -d '\000' | cut -c1-400 | sed -E 's/[0-9]{3}_S_[0-9]{3,5}/ID/g')
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) break ;; esac
    sleep "${S441_TICK:-30}"
done
say "${last:-nothing in the log}"
[[ $last = *"JOB DONE"* ]] || halt "the job did not end well; it is not sent again"
mkdir -p out
for f in adni/stage441/{memorise,read,recount,rule}.json adni/stage441/rule.txt adni/logs/stage441.log; do
    [ "$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")" = 0 ] || halt "$f is missing or looks as if it held a subject ID: not brought back"
    room
    for i in 1 2 3 4; do
        [ $i -lt 4 ] || halt "$f was not brought back whole"
        scp -q -o BatchMode=yes "$HOST:$R/$f" "out/$(basename $f)" && [ "$(remote "sha256sum $R/$f" | cut -c1-64)" = "$(sha256sum "out/$(basename $f)" | cut -c1-64)" ] && break
    done
done
say "WATCHER DONE"
