#!/bin/bash
# Stage 421's watcher: copies the frozen files, submits each job once, never one twice; brings back group results and recounts. DRY=1 in front: checks only.   bash go421.sh
# Three 1 mm networks, then the comparison. The networks are sent after stage 420's last graphics-card job, and wait while a job of the project's other threads waits for a card.
set -uo pipefail
(($# == 0)) || { echo "put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage421
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
jobs() { local x; x=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$x" && echo "$x"; }
send() { # NAME LOG RESOURCES SCRIPT...
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    local list out name=$1 log=$2 needs=$3 cmd; shift 3
    list=$(jobs) || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage421/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
room() { # nobody of the project's other threads waits for a graphics card
    local n list waiting
    for ((n = 0; n < 720; n++)); do
        list=$(jobs) && { waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | grep -v '^burden-s421' | tr '\n' ' ')
            [ -z "$waiting" ] && return 0
            [ -n "${DRY:-}" ] && { say "DRY, would wait for: $waiting"; return 0; }
            ((n % 15 == 0)) && say "waiting behind: $waiting"; }
        sleep 120
    done
    say "WATCHER STOPS: no room for 24 hours"; exit 1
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
    [ -n "${DRY:-}" ] && return 0
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/${1##*/}" < /dev/null || say "not copied: $1 (${n:-missing})"
}
again() { "$PY" recount421.py "$1" "$2" > "$3" 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }; tail -n 1 "$3"; }
copy() { local f; for f in "$@"; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage421/$f" < /dev/null && [ "$(remote "sha256sum $R/stage421/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }; done; say "files copied and checked"; }
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CARD="$GPU"  # the nodes that are left have V100s of 32 GB; the job looks once more
mkdir -p back
first() { # stage 420's cards go first: its last graphics-card job is in, or its watcher has stopped
    [ -n "${DRY:-}" ] && return 0
    local n; for ((n = 0; n < 720; n++)); do
        grep -q s420-auto-s2 ../stage420/submitted.txt 2> /dev/null && return 0
        flock -n ../stage420/watcher_train.lock true && [ -s ../stage420/submitted.txt ] && return 0
        ((n % 15 == 0)) && say "waiting for stage 420's networks to be sent"; sleep 120; done
    say "WATCHER STOPS: stage 420 not sent in 24 hours"; exit 1
}
if ! grep -q . submitted.txt 2> /dev/null; then
    first; room
    if [ -z "${DRY:-}" ]; then
        [ "$(remote "ls -d $R/stage421 $R/adni/stage421 2> /dev/null; ls $R/adni/runs | grep adni_n4_192_codebatch_predict0_small256 | head -1; echo ok" < /dev/null)" = ok ] || { say "a folder is there, or the cluster does not answer: stop"; exit 1; }
        remote "mkdir $R/stage421" < /dev/null || exit 1; copy NOTES.md local421.py warm.py whole421.py boxes421.npz job_train421.sh read421.py job_score421.sh
    fi
fi
for s in 42 1 2; do send burden-s421-small1mm-s$s stage421_s$s.log "$CARD" job_train421.sh $s; done
good=1; for s in 42 1 2; do ended stage421_s$s.log || good=0; done
for s in 42 1 2; do fetch logs/stage421_s$s.log; fetch stage421/curves/s$s.json; fetch stage421/repeat_s$s.json; done
[ $good = 1 ] || { say "WATCHER STOPS: a network failed"; exit 1; }
send burden-s421-compare stage421_compare.log "$CPU" job_score421.sh
[ -n "${DRY:-}" ] && exit 0
ended stage421_compare.log || { fetch logs/stage421_compare.log; say "WATCHER STOPS: the comparison"; exit 1; }
for f in stage421/{result,bias}.json stage421/draws.npz stage421/{rule,bias}.txt stage421/logs/{arms,result,bias,biasresult}.log logs/stage421_compare.log; do fetch $f; done
say "WATCHER DONE: $(tail -n 1 back/result.log); $(again back/draws.npz back/result.json back/recount.txt)"
