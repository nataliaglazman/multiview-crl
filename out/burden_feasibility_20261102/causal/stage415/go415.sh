#!/bin/bash
# Stage 415's watcher, second sending (the first crashed after 10 s: int16 boxes): copies the frozen files; waits until no graphics-card job of the project's other threads is waiting; submits the three training jobs once each, then, when all three
# ended well, the one CPU job once; brings back group results and recounts. Never submits a job twice. DRY=1 in front: checks only.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage415
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
FILES="NOTES.md local415.py warm.py whole415.py job_train415.sh read415.py job_score415.sh"
jobs() { local x; x=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$x" && echo "$x"; }
send() { # NAME LOG RESOURCES SCRIPT...
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    local list out name=$1 log=$2 needs=$3 cmd; shift 3
    list=$(jobs) || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage415/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
room() { # nobody of the project's other threads waits for a graphics card
    local n list waiting
    for ((n = 0; n < 720; n++)); do
        list=$(jobs) && { waiting=$(grep Pending <<< "$list" | grep -oE 'burden-s[0-9]+[a-z0-9-]*' | grep -v '^burden-s415' | tr '\n' ' ')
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
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
mkdir -p back
if ! grep -q . submitted.txt 2> /dev/null; then
    [ "$(remote "ls $R/adni/runs | grep small256 | head -1; ls -d $R/stage415_first_20261228 2> /dev/null; echo ok" < /dev/null)" = ok ] || { say "a run or an older folder is there, or the cluster does not answer: stop"; exit 1; }
    room
    if [ -z "${DRY:-}" ]; then
        remote "mv $R/stage415 $R/stage415_first_20261228 && mkdir $R/stage415" < /dev/null || exit 1
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage415/$f" < /dev/null && [ "$(remote "sha256sum $R/stage415/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
        done
        say "files copied and checked"
    fi
fi
for s in 42 1 2; do send burden-s415b-s$s stage415b_s$s.log "$GPU" job_train415.sh $s; done
good=1
for s in 42 1 2; do ended stage415b_s$s.log || good=0; done
if [ -z "${DRY:-}" ]; then for s in 42 1 2; do fetch logs/stage415b_s$s.log; fetch stage415/curves/s$s.json; fetch stage415/repeat_s$s.json; done; fi
[ $good = 1 ] || { say "WATCHER STOPS: a training job failed, nothing read"; exit 1; }
send burden-s415-compare stage415_compare.log "$CPU" job_score415.sh
[ -n "${DRY:-}" ] && exit 0
ended stage415_compare.log || { fetch logs/stage415_compare.log; fetch stage415/gate.json; say "WATCHER STOPS: the comparison"; exit 1; }
for f in stage415/{gate,result,bias}.json stage415/{draws,bias_draws}.npz stage415/{rule,bias}.txt stage415/logs/{arms,result,bias,biasresult}.log logs/stage415_compare.log; do fetch $f; done
"$PY" recount415.py back/draws.npz back/result.json > back/recount.txt 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }
say "WATCHER DONE: $(tail -n 1 back/result.log); $(tail -n 1 back/recount.txt)"
