#!/bin/bash
# Stage 418, yardstick 3: copies the frozen files, waits until no graphics-card job of the project's other threads is waiting, sends the labels and the two networks once,
# waits, brings back group results. Never submits a job twice. DRY=1 in front: checks only.   bash go418p7.sh
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage418/l7
cd "$S" || exit 1
source "$S/../../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
mkdir -p back; exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen_p7.sha256 || { say "a frozen file changed"; exit 1; }
FILES="$(awk '{print $2}' frozen_p7.sha256) frozen_p7.sha256"
jobs() { local x; x=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$x" && echo "$x"; }
send() { # NAME LOG RESOURCES SCRIPT...
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    local list out name=$1 log=$2 needs=$3 cmd; shift 3
    list=$(jobs) || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418p7/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
room() { # nobody of the project's other threads waits for a graphics card
    local n list waiting
    for ((n = 0; n < 720; n++)); do
        list=$(jobs) && { waiting=$(grep Pending <<< "$list" | grep -oE 'burden-s[0-9]+[a-z0-9-]*' | grep -v '^burden-s418' | tr '\n' ' ')
            [ -z "$waiting" ] && return 0
            [ -n "${DRY:-}" ] && { say "DRY, would wait for: $waiting"; return 0; }
            ((n % 15 == 0)) && say "waiting behind: $waiting"; }
        sleep 120
    done
    say "WATCHER STOPS: no room for 24 hours, nothing submitted"; exit 1
}
ended() { # LOG
    [ -n "${DRY:-}" ] && return 0
    local n last
    for ((n = 0; n < 2880; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-400)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep 30
    done
    say "$1: no end after 24 hours"; return 1
}
fetch() { # FILE under adni
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/${1##*/}" < /dev/null || say "not copied: $1 (${n:-missing})"
}
if ! grep -q . submitted.txt 2> /dev/null; then
    [ "$(remote "ls $R/adni/runs | grep -E '_labels418_' | head -1; ls -d $R/stage418p7 $R/adni/stage418p7 2> /dev/null; ls -d $R/adni/stage418p > /dev/null && echo ok" < /dev/null)" = ok ] || { say "a run or a folder is there, or the cluster does not answer: stop"; exit 1; }
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage418p7 $R/adni/stage418p7" < /dev/null || exit 1
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage418p7/$f" < /dev/null && [ "$(remote "sha256sum $R/stage418p7/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
        done
        say "files copied and checked"
    fi
fi
send burden-s418-labels stage418p7_make.log "$CPU" job_make418p7.sh
ended stage418p7_make.log || { say "WATCHER DONE: the labels did not end well"; exit 1; }
[ -n "${DRY:-}" ] || fetch stage418p7/logs/make.log
room
send burden-s418-aim742 stage418p7_742.log "$GPU" job_train418p7.sh 7 42
sleep "${GAP:-120}"
send burden-s418-aim842 stage418p7_842.log "$GPU" job_train418p7.sh 8 42
[ -n "${DRY:-}" ] && exit 0
for j in 742 842; do
    ended stage418p7_$j.log || bad=1
    fetch logs/stage418p7_$j.log; fetch stage418p7/curves/$j.json
done
say "WATCHER DONE${bad:+: a network did not end well}"
