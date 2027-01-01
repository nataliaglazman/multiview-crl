#!/bin/bash
# Stage 418, attempt M: copies the frozen files, sends the processor job that makes the splits, waits until no graphics-card job of the project's other threads is waiting, sends each split's network once,
# waits, brings back group results. Never submits a job twice. DRY=1 in front: checks only.   bash go418n2.sh a b
set -uo pipefail
[[ "$*" = "a b" ]] || { echo "bash go418n2.sh a b; DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage418/splits
cd "$S" || exit 1
source "$S/../../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
mkdir -p back; exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen_n2.sha256 || { say "a frozen file changed"; exit 1; }
FILES="$(awk '{print $2}' frozen_n2.sha256) frozen_n2.sha256"
jobs() { local x; x=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$x" && echo "$x"; }
send() { # NAME LOG RESOURCES SCRIPT...
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    local list out name=$1 log=$2 needs=$3 cmd; shift 3
    list=$(jobs) || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418n2/$* >> $D/adni/logs/$log 2>&1\""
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
    [ "$(remote "ls $R/adni/runs | grep -E '_new418[ab]_' | head -1; ls -d $R/stage418n2 $R/adni/stage418n2 2> /dev/null; echo ok" < /dev/null)" = ok ] || { say "a run or a folder is there, or the cluster does not answer: stop"; exit 1; }
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage418n2 $R/adni/stage418n2" < /dev/null || exit 1
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage418n2/$f" < /dev/null && [ "$(remote "sha256sum $R/stage418n2/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
        done
        say "files copied and checked"
    fi
fi
[ -n "${DRY:-}" ] || [ "$(remote "cd $R/stage418n2 && sha256sum -c --quiet frozen_n2.sha256 && sha256sum frozen_n2.sha256" < /dev/null | cut -c1-64)" = "$(sha256sum frozen_n2.sha256 | cut -c1-64)" ] || { say "the cluster's files are not the frozen ones"; exit 1; }
send burden-s418-splits stage418n2_make.log "$CPU" job_make418n2.sh
ended stage418n2_make.log || exit 1
room
for x in "$@"; do send burden-s418-split$x stage418n2_$x.log "$GPU" job_train418n2.sh $x; done
[ -n "${DRY:-}" ] && exit 0
for x in "$@"; do ended stage418n2_$x.log || bad=1; done
for x in "$@"; do fetch logs/stage418n2_$x.log; fetch stage418n2/curves/$x.json; done
fetch stage418n2/logs/make.log
if [ -z "${bad:-}" ]; then
    send burden-s418-splitread stage418n2.log "$CPU" job_score418n2.sh
    ended stage418n2.log || bad=1
    for f in logs/stage418n2.log stage418n2/result.{txt,json} stage418n2/logs/{sets,reads,bias,result}.log; do fetch $f; done
fi
say "WATCHER DONE${bad:+: a network did not end well}"
