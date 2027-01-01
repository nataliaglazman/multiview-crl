#!/bin/bash
# Stage 428's watcher: copies the frozen files, submits each job once, never one twice; brings back group results and recounts. DRY=1 in front: checks only.   bash go428.sh
# Twenty-four 2 mm networks, then the comparison. Two networks at a time, in the order of the notes; none is sent while another job of the project waits for a graphics card, before stage 427's three have been sent, or once 20 GPU hours are used.
set -uo pipefail
(($# == 0)) || { echo "put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage428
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
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage428/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
AT_ONCE=${AT_ONCE:-2}
ALL=(); for c in 256 1024 64 128; do for s in 42 1 2; do for k in small one; do ALL+=("$k $c $s"); done; done; done  # the order of the notes; neither gate P nor two jobs of one kind and seed meet
finished() { remote "cd $R/adni/logs; for f in stage428_*_c*_s*.log; do tail -n 1 \$f | cut -c1-300 | sed \"s/^/\$f /\"; done 2> /dev/null" < /dev/null | tr -d '\000'; }
wait_turn() { # fewer than AT_ONCE of ours under way; nobody else of the project waits for a card; stage 427 sent; hours left
    [ -n "${DRY:-}" ] && return 0
    local n list ends going waiting hours
    for ((n = 0; n < 1440; n++)); do
        ends=$(finished); list=$(jobs) || { sleep 60; continue; }
        grep "JOB FAILED" <<< "$ends" && { say "WATCHER STOPS: a network failed"; exit 1; }
        going=$(($(grep -c 's428-net' submitted.txt 2> /dev/null) - $(grep -c "JOB DONE" <<< "$ends")))
        waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | tr '\n' ' ')
        hours=$(remote "cat $R/adni/stage428/seconds_* 2> /dev/null" < /dev/null | awk '{s += $1} END {printf "%.2f", s / 3600}')
        awk "BEGIN {exit !($hours > 20)}" && { say "WATCHER STOPS: $hours GPU hours are used"; exit 1; }
        [ "$going" -lt "$AT_ONCE" ] && [ -z "$waiting" ] && grep -q auto1mm-s2 ../stage427/submitted.txt 2> /dev/null && return 0
        ((n % 20 == 0)) && say "$going under way, $hours GPU hours used, waiting for a card: ${waiting:-nobody}"
        sleep 60
    done
    say "WATCHER STOPS: no turn for 24 hours"; exit 1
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
again() { "$PY" recount428.py "$1" "$2" > "$3" 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }; tail -n 1 "$3"; }
copy() { local f; for f in "$@"; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage428/$f" < /dev/null && [ "$(remote "sha256sum $R/stage428/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }; done; say "files copied and checked"; }
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CARD="$GPU"  # the nodes that are left have V100s of 32 GB; the job looks once more
mkdir -p back
if ! grep -q . submitted.txt 2> /dev/null; then
    if [ -z "${DRY:-}" ]; then
        [ "$(remote "ls -d $R/stage428 $R/adni/stage428 2> /dev/null; ls $R/adni/runs | grep -E 'adni_n4_96_codebatch_predict0_(small256w4_)?c(64|128|256|1024)_20k_j1p5_aeenc' | head -1; echo ok" < /dev/null)" = ok ] || { say "a folder is there, or the cluster does not answer: stop"; exit 1; }
        remote "mkdir $R/stage428" < /dev/null || exit 1; copy NOTES.md check428.py job_train428.sh read428.py job_score428.sh
    fi
fi
for x in "${ALL[@]}"; do read -r k c s <<< "$x"
    grep -qxF "burden-s428-net-$k-c$c-s$s" submitted.txt 2> /dev/null && continue
    wait_turn; send "burden-s428-net-$k-c$c-s$s" "stage428_${k}_c${c}_s$s.log" "$CARD" job_train428.sh "$k" "$c" "$s"
done
good=1; for x in "${ALL[@]}"; do read -r k c s <<< "$x"; ended "stage428_${k}_c${c}_s$s.log" || good=0; done
[ -n "${DRY:-}" ] || for x in "${ALL[@]}"; do read -r k c s <<< "$x"; fetch "logs/stage428_${k}_c${c}_s$s.log"; fetch "stage428/curves/${k}_c${c}_s$s.json"; done
[ $good = 1 ] || { say "WATCHER STOPS: a network failed"; exit 1; }
send burden-s428-compare stage428_compare.log "$CPU" job_score428.sh
[ -n "${DRY:-}" ] && exit 0
ended stage428_compare.log || { fetch logs/stage428_compare.log; say "WATCHER STOPS: the comparison"; exit 1; }
for f in stage428/{result,bias,plot}.json stage428/draws.npz stage428/bias_draws.npz stage428/{rule,bias}.txt stage428/logs/{arms,result,bias,biasresult}.log logs/stage428_compare.log; do fetch $f; done
say "WATCHER DONE: $(tail -n 1 back/result.log); $(again back/draws.npz back/result.json back/recount.txt)"
