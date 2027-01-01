#!/bin/bash
# Stage 447's watcher: the first job at once, the second after stage 427's readings; each sent once, never twice. Brings back group results and recounts.   DRY=1 in front: checks only.
set -uo pipefail
(($# == 0)) || { echo "put DRY=1 in front for a dry run"; exit 1; }
cd "$(dirname "$0")" || exit 1; source ../stage368/resources.sh
PY=/home/ng24/miniconda3/envs/monai_env/bin/python FILES="NOTES.md own447.py known447.json job447.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
[ -s approved.txt ] || { say "no approval on file"; exit 1; }
jobs() { local x; x=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$x" && echo "$x"; }
copy() {
    remote "mkdir -p $R/stage447" < /dev/null || { say "no folder"; exit 1; }
    for f in $FILES frozen.sha256; do scp -q -o BatchMode=yes $f "$HOST:$R/stage447/$f" < /dev/null || { say "$f was not copied"; exit 1; }; done
    remote "cd $R/stage447 && sha256sum -c --quiet frozen.sha256" < /dev/null || { say "the copies differ"; exit 1; }; say "files copied and checked"; }
send() { # now|late
    local name=burden-s447-own-$1 log=stage447_$1.log list cmd out
    grep -qxF $name submitted.txt 2> /dev/null && return 0
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage447/job447.sh $1 >> $D/adni/logs/$log 2>&1\""
    list=$(jobs) || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    echo $name >> submitted.txt
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "WATCHER STOPS: Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    say "submitted $name"
}
ended() { # LOG
    local n x
    for ((n = 0; n < 1440; n++)); do
        x=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-500)
        case "$x" in *"JOB DONE"*) say "$x"; return 0 ;; *"JOB FAILED"*) say "WATCHER STOPS: $x"; exit 1 ;; esac
        sleep 15
    done
    say "WATCHER STOPS: $1 has not ended after six hours"; exit 1
}
bring() { # now|late
    local f n; mkdir -p back/$1
    for f in result.txt result.json draws.npz gate.json check.json; do
        n=$(remote "test -s $R/adni/stage447/$1/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage447/$1/$f" < /dev/null)
        [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage447/$1/$f" back/$1/$f < /dev/null || { say "WATCHER STOPS: not copied: $1/$f (${n:-missing})"; exit 1; }
    done
    $PY recount447.py back/$1/draws.npz back/$1/result.json > back/$1/recount.txt 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }
    say "READY $1: second program $(tail -n 1 back/$1/recount.txt)"
}
[ -n "${DRY:-}" ] && { send now; send late; exit 0; }
[ -s submitted.txt ] || copy
send now; ended stage447_now.log; bring now
for ((n = 0; n < 1440; n++)); do
    [ "$(remote "grep -a -c 'READING DONE' $R/adni/logs/stage427b_compare.log 2> /dev/null; true" < /dev/null)" = 1 ] && break
    tail -n 1 ../stage427/watch2.log | grep -q "WATCHER STOPS" && { say "WATCHER STOPS: stage 427 has stopped"; exit 1; }
    sleep 60
done
((n < 1440)) || { say "WATCHER STOPS: stage 427 has no readings after 24 hours"; exit 1; }
send late; ended stage447_late.log; bring late
say "WATCHER DONE"
