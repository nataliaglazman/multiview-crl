#!/bin/bash
# Stage 420's watcher: copies the frozen files, submits each job once, never one twice; brings back group results and recounts. DRY=1 in front: checks only.   bash go420.sh first|train
# first: the job on saved codes. train: own-scan contrastive networks, then the autoencoders, the changed scans, the comparison. Graphics-card jobs wait while a job of the project's other threads waits
# for a card.
set -uo pipefail
PART=${1:-}; case "$PART" in first|train) ;; *) echo "first or train"; exit 1 ;; esac; (($# == 1)) || { echo "put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage420
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher_$PART.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet "$([ $PART = first ] && echo frozen_first.sha256 || echo frozen.sha256)" || { say "a frozen file changed"; exit 1; }
CARDS=32400 STYLE=900 ONE=4500  # seconds of graphics cards: in all, for the changed scans, for one contrastive run
jobs() { local x; x=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$x" && echo "$x"; }
send() { # NAME LOG RESOURCES SCRIPT...
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    local list out name=$1 log=$2 needs=$3 cmd; shift 3
    list=$(jobs) || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage420/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
room() { # nobody of the project's other threads waits for a graphics card
    local n list waiting
    for ((n = 0; n < 720; n++)); do
        list=$(jobs) && { waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | grep -v '^burden-s42[01]' | tr '\n' ' ')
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
again() { "$PY" recount420.py "$1" "$2" > "$3" 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }; tail -n 1 "$3"; }
copy() { local f; for f in "$@"; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage420/$f" < /dev/null && [ "$(remote "sha256sum $R/stage420/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }; done; say "files copied and checked"; }
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
mkdir -p back
if [ "$PART" = first ]; then
    if ! grep -q . submitted.txt 2> /dev/null && [ -z "${DRY:-}" ]; then
        [ "$(remote "ls -d $R/stage420 $R/adni/stage420 2> /dev/null; echo ok" < /dev/null)" = ok ] || { say "a folder is there, or the cluster does not answer: stop"; exit 1; }
        remote "mkdir $R/stage420" < /dev/null || exit 1; copy NOTES.md read420.py job_first420.sh
    fi
    send burden-s420-first stage420_first.log "$CPU" job_first420.sh
    ended stage420_first.log || { fetch logs/stage420_first.log; fetch stage420/gate.json; say "WATCHER STOPS: the first job"; exit 1; }
    for f in stage420/{gate,first}.json stage420/first_draws.npz stage420/first.txt stage420/logs/{first,firstresult}.log logs/stage420_first.log; do fetch $f; done
    [ -n "${DRY:-}" ] || say "WATCHER DONE first: $(again back/first_draws.npz back/first.json back/recount_first.txt)"
    exit 0
fi
[ -n "${DRY:-}" ] || grep -q . submitted.txt || { say "the first job goes first"; exit 1; }
if ! grep -q s420-own submitted.txt 2> /dev/null; then
    [ "$(remote "ls $R/adni/runs | grep own256 | head -1; echo ok" < /dev/null)" = ok ] || { say "a run is there, or the cluster does not answer: stop"; exit 1; }
    room; [ -n "${DRY:-}" ] || copy local420.py warm.py whole420.py style420.py job_train420.sh job_style420.sh job_final420.sh
fi
for s in 42 1 2; do send burden-s420-own-s$s stage420_own_s$s.log "$GPU" job_train420.sh own $s second $ONE; done
good=1; for s in 42 1 2; do ended stage420_own_s$s.log || good=0; done
for s in 42 1 2; do fetch logs/stage420_own_s$s.log; fetch stage420/curves/own_s$s.json; fetch stage420/repeat_own_s$s.json; done
[ $good = 1 ] || { say "WATCHER STOPS: a contrastive run failed"; exit 1; }
if [ ! -e plan.txt ] && [ -z "${DRY:-}" ]; then # the look and the limit of the autoencoders, once, by the rule in NOTES.md
    spent=0 pace=0; for s in 42 1 2; do
        x=$(remote "cat $R/adni/stage420/DONE_own_s$s" < /dev/null); [[ "$x" =~ ^[0-9]+$ ]] || { say "no seconds of seed $s: stop"; exit 1; }; spent=$((spent + x))
        p=$(tail -n 1 back/stage420_own_s$s.log | grep -oE '[0-9.]+s/step' | tr -d 's/tep'); [[ "$p" =~ ^[0-9.]+$ ]] || { say "no pace of seed $s: stop"; exit 1; }; pace=$(awk "BEGIN{print $pace + $p / 3}"); done
    awk -v spent=$spent -v pace=$pace -v all=$CARDS -v style=$STYLE 'BEGIN{limit = int((all - style - spent) / 3); need = 20500 * (.24 + pace - .12) + 600; print (need <= limit ? "second" : "same"), limit, "| contrastive runs", spent, "s,", pace, "s a step; an autoencoder with a second look needs about", int(need), "s"}' > plan.txt
fi
[ -n "${DRY:-}" ] && { look=second limit=5000; } || { read -r look limit _ < plan.txt; say "plan: $(cat plan.txt)"; }
grep -q s420-auto submitted.txt 2> /dev/null || room
for s in 42 1 2; do send burden-s420-auto-s$s stage420_auto_s$s.log "$GPU" job_train420.sh auto $s $look $limit; done
for s in 42 1 2; do ended stage420_auto_s$s.log || good=0; done
for s in 42 1 2; do fetch logs/stage420_auto_s$s.log; fetch stage420/curves/auto_s$s.json; fetch stage420/repeat_auto_s$s.json; fetch stage420/share_s$s.json; done
[ $good = 1 ] || { say "WATCHER STOPS: an autoencoder failed"; exit 1; }
grep -q s420-style submitted.txt 2> /dev/null || room
send burden-s420-style stage420_style.log "$GPU" job_style420.sh
ended stage420_style.log || { fetch logs/stage420_style.log; say "WATCHER STOPS: the changed scans"; exit 1; }
fetch stage420/style_report.json; fetch logs/stage420_style.log
send burden-s420-compare stage420_compare.log "$CPU" job_final420.sh
[ -n "${DRY:-}" ] && exit 0
ended stage420_compare.log || { fetch logs/stage420_compare.log; say "WATCHER STOPS: the comparison"; exit 1; }
for f in stage420/{result,bias}.json stage420/{draws,bias_draws}.npz stage420/{rule,bias}.txt stage420/logs/{arms,result,bias,biasresult}.log logs/stage420_compare.log; do fetch $f; done
say "WATCHER DONE: $(tail -n 1 back/result.log); $(again back/draws.npz back/result.json back/recount.txt)"
