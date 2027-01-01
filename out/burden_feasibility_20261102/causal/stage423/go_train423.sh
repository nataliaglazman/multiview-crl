#!/bin/bash
# Stage 423: sends the three training jobs, each once, waits, then the comparison (no graphics card) and the recount.   nohup bash go_train423.sh     DRY=1 in front shows the commands only
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1; [ $# = 0 ] || exit 1
source ../stage368/resources.sh
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
say() { echo "$(date '+%F %T') $*"; }
die() { say "WATCHER STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || die "another watcher runs"
sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"
remote "cd $R/stage423 && sha256sum -c --quiet train.sha256 && sha256sum RULES.md job_train423.sh job_score423.sh | cut -c1-64" < /dev/null | cmp -s - <(sha256sum RULES.md job_train423.sh job_score423.sh | cut -c1-64) || die "the cluster's files differ"
ended() { # LOG
    local n last; for ((n = 0; n < 2880; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-300)
        case "$last" in *"JOB DONE"*) say "$1: $last"; return 0 ;; *"JOB FAILED"*) say "$1: $last"; return 1 ;; esac; sleep 30; done
    say "$1: no end after 24 hours"; return 1
}
send() { # NAME LOG RESOURCES COMMAND
    local list waiting n out cmd; grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    for ((n = 0; n < 720; n++)); do
        list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" && {
            grep -q "$1 " <<< "$list" && die "$1 exists"
            waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | grep -v '^burden-s423' | tr '\n' ' '); [ -z "$waiting" ] && break; ((n % 15 == 0)) && say "waiting behind: $waiting"; }
        sleep 60; done
    [ "$n" -lt 720 ] || die "no room in 12 hours"
    [ "$(remote "test -e $R/adni/logs/$2 && echo there || echo none" < /dev/null)" = none ] || die "$2 exists or no answer"
    cmd="runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $3 --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && $4 >> $D/adni/logs/$2 2>&1\""
    [ -n "${DRY:-}" ] && { say "would send: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || die "refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"
    echo "$1" >> submitted.txt; say "sent $1"
}
fetch() { local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null); [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/${1##*/}" < /dev/null || say "not copied: $1 (${n:-missing})"; }
mkdir -p back
for s in 42 1 2; do send burden-s423-s$s stage423_s$s.log "$GPU" "bash $D/stage423/job_train423.sh $s"; done
[ -n "${DRY:-}" ] && exit 0
good=1; for s in 42 1 2; do ended stage423_s$s.log || good=0; done
for s in 42 1 2; do for f in logs/stage423_s$s.log stage423/curves/s$s.json stage423/repeat_s$s.json; do fetch $f; done; done
[ $good = 1 ] || die "a network failed"
send burden-s423-compare stage423_compare.log "$CPU" "bash $D/stage423/job_score423.sh"
ended stage423_compare.log || die "the comparison"
for f in result.json rule.txt draws.npz bias.json bias.txt; do fetch stage423/read/$f; done
"$PY" recount423.py back/draws.npz back/result.json > back/recount.txt 2>&1 || die "the second program does not agree"
say "WATCHER DONE: $(head -n 1 back/rule.txt); $(tail -n 1 back/recount.txt)"
