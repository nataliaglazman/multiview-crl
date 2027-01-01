#!/bin/bash
# Stage 445 (rules: RULES.md, RULES_ADD.md, both frozen): sends the three training jobs, each once, waits for them, then sends the one scoring job, once. After stage 438's go438.sh.
#   DRY=1 bash go445.sh     every check, nothing copied or sent
#   bash go445.sh           goes on in the background (log: wait.log), also after the session that started it has ended
# It refuses to start without approved.txt (who said yes, when, to what), or if a file changed after the rehearsal (tested.sha256). A name is written into submitted.txt only once the job is there; a name in it is never sent again.
# A send that Run:ai does not take is tried again every 5 minutes for at most an hour, and only while the job list answers and does not show the job. A job that fails or reaches its limit is not sent again:
# this script then stops, sends nothing more and brings back the logs. Group results come back to back/.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=${S445_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage445}
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go445.sh")" go445.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source "${S445_RESOURCES:-../stage368/resources.sh}"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
for f in frozen.sha256 frozen_add.sha256; do [ -s $f ] && sha256sum -c $f > /dev/null 2>&1 || halt "the rules are not frozen, or changed ($f)"; done
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null 2>&1 || halt "not rehearsed, or a file changed after the rehearsal"
[ -n "${DRY:-}" ] || [ -s approved.txt ] || halt "no approved.txt: Natalia's own yes is not noted"
FILES="RULES.md RULES_ADD.md encode445.py score445.py second445.py check445.py job_train445.sh job_score445.sh"
WAIT=${S445_WAIT:-60} RETRY=${S445_RETRY:-300} HOUR=${S445_HOUR:-3600} LONG=${S445_LONG:-48}
touch submitted.txt trying.txt; mkdir -p back
sent() { grep -qxF "$1" submitted.txt; }
UNTIL="" # the end of the hour in which sends that were not taken are tried again
wait_or_give_up() { [ -n "$UNTIL" ] || UNTIL=$((SECONDS + HOUR)); [ $((SECONDS + RETRY)) -le "$UNTIL" ] || return 1; sleep "$RETRY"; }
send() { # NAME LOG SCRIPT...: 0 the job is there; 1 it could not be sent
    local name=$1 log=$2 jobs out cmd there; shift 2
    sent "$name" && return 0
    [ "$(wc -l < submitted.txt)" -lt 4 ] || halt "the four jobs are used up"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage445/$* >> $D/adni/logs/$log 2>&1\""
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
ended() { # LOG: waits for the job's own last line. 0 done, 1 failed, 2 no end
    [ -n "${DRY:-}" ] && return 0
    local n last
    for ((n = 0; n < LONG * 60; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-600)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$1: $last"; return 1 ;; esac
        sleep "$WAIT"
    done
    say "$1: no end after $LONG hours"; return 2
}
fetch() { # FILES under adni, group results only; whole files only
    local f n i free
    [ -n "${DRY:-}" ] && return 0
    for f in "$@"; do
        n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
        [ "$n" = 0 ] || { say "not brought back: $f (${n:-missing})"; continue; }
        for i in 1 2 3; do
            free=$(df -BM --output=avail "$S" | tail -n 1 | tr -dc 0-9); [ "${free:-0}" -ge 1024 ] || { say "only ${free:-?} MB free on this machine's disk"; sleep "$RETRY"; continue; }
            scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/$(basename "$f")" && [ "$(remote "sha256sum $R/adni/$f" | cut -c1-64)" = "$(sha256sum "back/$(basename "$f")" | cut -c1-64)" ] && continue 2
        done
        say "not brought back whole: $f"
    done
}
if ! [ -s copied.txt ]; then
    [ "$(remote "test -e $R/stage445 -o -e $R/adni/stage445 && echo there || echo none")" = none ] || halt "the cluster has a stage 445 already, or does not answer"
    list=$( { sed -n 's/^for pair in \(.*\); do$/\1/p' job_train445.sh | tr ' ' '\n' | grep -v '^stage445/' | sed "s#^#$D/#; s#:# #"
        grep '^check ' job_score445.sh | grep -v 'stage445/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##"; } | sort -u)
    bad=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; for s in 1 2 3; do for k in con ae; do for f in $D/adni/stage364/exports/\${k}_32x4_s\${s}_step20000.npz $D/adni/runs/\$(cat $D/adni/stage364/DONE_\${k}_32x4_s\$s)/model.pt; do [ -s \$f ] || echo \$f; done; done; done; echo checked" <<< "$list") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    say "$(wc -l <<< "$list") files on the cluster are the checked ones; stage 364's six networks and their codes are there"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 300 ] || halt "only ${free:-?} GB free"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage445 $R/adni/stage445" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage445/$f" && [ "$(remote "sha256sum $R/stage445/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        date '+%F %T' > copied.txt; say "files copied and checked"
    fi
fi
unsent=""; for s in 1 2 3; do send "burden-s445-d-s$s" "stage445_d_s$s.log" job_train445.sh $s || unsent="$unsent $s"; done
[ -z "$unsent" ] || halt "not sent: seed$unsent. Those that were sent go on by themselves; run this script again to send the rest"
bad=""; for s in 1 2 3; do ended "stage445_d_s$s.log" || bad="$bad $s"; fetch "logs/stage445_d_s$s.log"; done
[ -z "$bad" ] || halt "no good end: seed$bad. Nothing more is sent and nothing is read"
send burden-s445-score stage445_score.log job_score445.sh || halt "the scoring job is not sent; run this script again"
ended stage445_score.log; ok=$?
fetch logs/stage445_score.log
[ $ok = 0 ] || { fetch stage445/out/result.txt; halt "the scoring job did not end well"; }
fetch stage445/out/result.txt stage445/out/result.json
say "${DRY:+DRY RUN PASSES. }END"
