#!/bin/bash
# Stage 438 (rules: RULES.md, frozen; RULES_ADD.md, frozen): sends the eight training jobs, each once, waits for them, then sends the one reading job, once.
#   DRY=1 bash go438.sh     every check, nothing copied or sent
#   bash go438.sh           goes on in the background (log: wait.log)
# It refuses to start without frozen.sha256, frozen_add.sha256 and tested.sha256, or if a file changed since. A name is written into submitted.txt only once the job is there, and a name in it is never sent again.
# A send that fails is tried again every 5 minutes for at most an hour in all, and only while the job list answers and does not show the job; no answer (an expired login) is not a failed job. A job that fails or reaches
# its hour limit is not sent again; its split is then read with the copy that is left (RULES.md). Run again after a stop, it goes on with what was not sent yet. Group results come back to back/.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=${S438_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage438}
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go438.sh")" go438.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source "${S438_RESOURCES:-../stage368/resources.sh}"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
for f in frozen.sha256 frozen_add.sha256; do [ -s $f ] && sha256sum -c $f > /dev/null 2>&1 || halt "the rules are not frozen, or changed ($f)"; done
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null 2>&1 || halt "not rehearsed, or a file changed after the rehearsal"
FILES="RULES.md RULES_ADD.md saved438.txt check438.py read438.py inner438.py inner438.txt job_train438.sh job_read438.sh"
RUNS="T_a_42 AE_a_42 T_b_42 AE_b_42 T_a_1 AE_a_1 T_b_1 AE_b_1" WAIT=${S438_WAIT:-60} RETRY=${S438_RETRY:-300} HOUR=${S438_HOUR:-3600} LONG=${S438_LONG:-48}
touch submitted.txt trying.txt; mkdir -p back
name_of() { local x=${1,,}; echo "burden-s438-${x//_/-}"; }
log_of() { echo "stage438_${1,,}.log"; }
sent() { grep -qxF "$1" submitted.txt; }
UNTIL="" # the end of the hour in which failed sends are tried again
wait_or_give_up() { [ -n "$UNTIL" ] || UNTIL=$((SECONDS + HOUR)); [ $((SECONDS + RETRY)) -le "$UNTIL" ] || return 1; sleep "$RETRY"; }
send() { # NAME LOG RESOURCES SCRIPT...: 0 the job is there; 1 it could not be sent
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    sent "$name" && return 0
    [ -n "${DRY:-}" ] || room  # the names must be written down
    [[ $name = *-read ]] || [ "$(grep -vc -- '-read$' submitted.txt)" -lt 8 ] || halt "the eight training runs are used up"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage438/$* >> $D/adni/logs/$log 2>&1\""
    while :; do
        if jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs"; then
            there=$(remote "test -e $R/adni/logs/$log && echo there || echo none")
            if grep -q "$name " <<< "$jobs" || [ "$there" = there ]; then
                grep -qxF "$name" trying.txt || halt "$name exists on the cluster, or its log does, but this script never sent it"
                echo "$name" >> submitted.txt; say "$name is on the cluster: sent"; return 0
            fi
            if [ "$there" = none ]; then
                [ -n "${DRY:-}" ] && { say "DRY, would send: $cmd"; return 0; }
                grep -qxF "$name" trying.txt || echo "$name" >> trying.txt
                if out=$(remote "$cmd" 2>&1); then echo "$name" >> submitted.txt; say "sent $name"; return 0; fi
                say "$name was not taken: $(tail -n 1 <<< "$out" | cut -c1-200)"
            else say "the cluster does not answer; $name is not sent yet"; fi
        else
            [ -n "${DRY:-}" ] && halt "Run:ai does not answer (login expired?): $(tail -n 1 <<< "$jobs" | cut -c1-160)"
            say "Run:ai does not answer (login expired?); $name is not sent yet: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
        fi
        [ -z "${DRY:-}" ] || halt "the cluster does not answer"
        wait_or_give_up || { say "$name could not be sent within the hour"; return 1; }
    done
}
ended() { # LOG HOURS: waits for the job's own last line. 0 done, 1 failed, 2 no end
    [ -n "${DRY:-}" ] && return 0
    local n last
    for ((n = 0; n < $2 * 60; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-600)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$1: $last"; return 1 ;; esac
        sleep "$WAIT"
    done
    say "$1: no end after $2 hours"; return 2
}
room() { # waits until this disk has 1 GB free: a full disk cuts files off without a word
    local free said=""
    while free=$(df -BM --output=avail "$S" | tail -n 1 | tr -dc 0-9); [ "${free:-0}" -lt 1024 ]; do
        [ -n "$said" ] || { said=1; say "only ${free:-?} MB free on this machine's disk: waiting for 1 GB"; }
        sleep "$RETRY"
    done
    [ -z "$said" ] || say "there is room again: $free MB"
}
fetch() { # FILES under adni, group results only; whole files only
    local f n i
    [ -n "${DRY:-}" ] && return 0
    for f in "$@"; do
        n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
        [ "$n" = 0 ] || { say "not brought back: $f (${n:-missing})"; continue; }
        for i in 1 2 3; do
            room
            scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/$(basename "$f")" && [ "$(remote "sha256sum $R/adni/$f" | cut -c1-64)" = "$(sha256sum "back/$(basename "$f")" | cut -c1-64)" ] && continue 2
        done
        say "not brought back whole: $f"
    done
}
if ! [ -s copied.txt ]; then
    [ "$(remote "test -e $R/stage438 -o -e $R/adni/stage438 && echo there || echo none")" = none ] || halt "the cluster has a stage 438 already, or does not answer"
    # every file that the job scripts and the addition name by checksum, but this stage's own; and every saved file
    list=$( { grep -ohE 'stage[0-9a-z/_]+\.[a-z]+:[0-9a-f]{12}' job_train438.sh | grep -v '^stage438/' | sed "s#^#$D/#; s#:# #"
        grep '^check ' job_read438.sh | grep -v 'check \$H/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##"
        sed "s#^#$D/#" inner438.txt; sed "s#^#$D/adni/#" saved438.txt; } | sort -u)
    bad=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked" <<< "$list") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    say "$(wc -l <<< "$list") files on the cluster are the checked ones, $(grep -c . saved438.txt) of them saved scans, lists, runs and codes"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 300 ] || halt "only ${free:-?} GB free"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage438 $R/adni/stage438" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage438/$f" && [ "$(remote "sha256sum $R/stage438/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        date '+%F %T' > copied.txt; say "files copied and checked"
    fi
fi
unsent=""; for x in $RUNS; do IFS=_ read -r m s i <<< "$x"; send "$(name_of $x)" "$(log_of $x)" "$GPU" job_train438.sh $m $s $i || unsent="$unsent $x"; done
[ -z "$unsent" ] || halt "not sent:$unsent. Those that were sent go on by themselves; run this script again to send the rest and to read"
done_=" " open=""
for x in $RUNS; do ended "$(log_of $x)" "$LONG"; case $? in 0) done_="$done_$x " ;; 2) open="$open $x" ;; esac; done
for x in $RUNS; do
    fetch "logs/$(log_of $x)"
    [[ $done_ = *" $x "* ]] && { IFS=_ read -r m s i <<< "$x"; fetch "stage438/curves/${m}_${s}_s$i.json"; }
done
[ -z "$open" ] || halt "no end yet:$open; nothing is read. Run this script again to go on waiting"
if [ -z "${DRY:-}" ]; then
    both=""; for s in a b; do [[ $done_ = *" T_${s}_"* && $done_ = *" AE_${s}_"* ]] && both="$both $s"; done
    say "ended well:$done_"; [ -n "$both" ] || halt "no split has a run of both models; nothing is read"
fi
send burden-s438-read stage438_read.log "$CPU" job_read438.sh || halt "the reading job is not sent; run this script again"
ended stage438_read.log 24 || { fetch logs/stage438_read.log stage438/gates.json; halt "the reading job"; }
fetch stage438/{result,join,gates}.json stage438/rule.txt logs/stage438_read.log
[ -n "${DRY:-}" ] || if grep -q "INNER READ" back/stage438_read.log; then fetch stage438/inner.{json,txt}; else say "the inner layer was not read; see back/stage438_read.log"; fi
say "${DRY:+DRY RUN PASSES. }END"
