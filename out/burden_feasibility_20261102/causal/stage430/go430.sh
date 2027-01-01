#!/bin/bash
# Stage 430's watcher: copies the frozen files, submits each job once, never one twice; brings back group results and recounts. DRY=1 in front: checks only.   bash go430.sh
# Twelve 2 mm networks, then the comparison. Two at a time, in the order of the notes; none is sent before Natalia's yes stands in approved.txt, before all of stage 428's networks have ended, while another job of the
# project waits for a graphics card, or when 12 GPU hours could be passed.
set -uo pipefail
(($# == 0)) || { echo "put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage430
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
grep -q "Natalia" approved.txt 2> /dev/null || [ -n "${DRY:-}" ] || { echo "no approval in approved.txt"; exit 1; }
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
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage430/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
AT_ONCE=${AT_ONCE:-2}
ALL=(); for k in 1024 64 avg cell; do for s in 42 1 2; do ALL+=("$k $s"); done; done  # the order of the notes
finished() { remote "cd $R/adni/logs; for f in stage430_*_s*.log; do tail -n 1 \$f | cut -c1-300 | sed \"s/^/\$f /\"; done 2> /dev/null" < /dev/null | tr -d '\000'; }
before() { [ "$(remote "ls $R/adni/stage428/DONE_*_c*_s* 2> /dev/null | wc -l" < /dev/null)" = 24 ]; }  # stage 428's networks have ended
wait_turn() { # fewer than AT_ONCE of ours under way; nobody else of the project waits for a card; stage 428 trained; hours left
    [ -n "${DRY:-}" ] && return 0
    local n list ends going waiting hours
    for ((n = 0; n < 1440; n++)); do
        ends=$(finished); list=$(jobs) || { sleep 60; continue; }
        grep "JOB FAILED" <<< "$ends" && { say "WATCHER STOPS: a network failed"; exit 1; }
        going=$(($(grep -c 's430-net' submitted.txt 2> /dev/null) - $(grep -c "JOB DONE" <<< "$ends")))
        waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | tr '\n' ' ')
        hours=$(remote "cat $R/adni/stage430/seconds_* 2> /dev/null" < /dev/null | awk '{s += $1} END {printf "%.2f", s / 3600}')
        [ "$going" -eq 0 ] && awk "BEGIN {exit !($hours + 1 > 12)}" && { say "WATCHER STOPS: $hours GPU hours are used"; exit 1; }
        [ "$going" -lt "$AT_ONCE" ] && [ -z "$waiting" ] && awk "BEGIN {exit !($hours + $going + 1 <= 12)}" && before && return 0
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
again() { "$PY" recount430.py "$1" "$2" > "$3" 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }; tail -n 1 "$3"; }
copy() { local f; for f in "$@"; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage430/$f" < /dev/null && [ "$(remote "sha256sum $R/stage430/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }; done; say "files copied and checked"; }
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CARD="$GPU"  # the nodes that are left have V100s of 32 GB; the job looks once more
mkdir -p back
if ! grep -q . submitted.txt 2> /dev/null; then
    if [ -z "${DRY:-}" ]; then
        [ "$(remote "ls -d $R/stage430 $R/adni/stage430 2> /dev/null; ls $R/adni/runs | grep -E 'adni_n4_96_codebatch_predict0_small(64|1024|avg|cell)w4_' | head -1; echo ok" < /dev/null)" = ok ] || { say "a folder is there, or the cluster does not answer: stop"; exit 1; }
        remote "mkdir $R/stage430" < /dev/null || exit 1; copy NOTES.md local430.py whole430.py boxes430.npz job_train430.sh read430.py job_score430.sh
    fi
fi
for x in "${ALL[@]}"; do read -r k s <<< "$x"
    grep -qxF "burden-s430-net-$k-s$s" submitted.txt 2> /dev/null && continue
    wait_turn; send "burden-s430-net-$k-s$s" "stage430_${k}_s$s.log" "$CARD" job_train430.sh "$k" "$s"
done
good=1; for x in "${ALL[@]}"; do read -r k s <<< "$x"; ended "stage430_${k}_s$s.log" || good=0; done
[ -n "${DRY:-}" ] || for x in "${ALL[@]}"; do read -r k s <<< "$x"; fetch "logs/stage430_${k}_s$s.log"; fetch "stage430/curves/${k}_s$s.json"; done
[ $good = 1 ] || { say "WATCHER STOPS: a network failed"; exit 1; }
send burden-s430-compare stage430_compare.log "$CPU" job_score430.sh
[ -n "${DRY:-}" ] && exit 0
ended stage430_compare.log || { fetch logs/stage430_compare.log; say "WATCHER STOPS: the comparison"; exit 1; }
for f in stage430/{result,bias,plot}.json stage430/draws.npz stage430/bias_draws.npz stage430/{rule,bias}.txt stage430/logs/{arms,result,bias,biasresult}.log logs/stage430_compare.log; do fetch $f; done
say "WATCHER DONE: $(tail -n 1 back/result.log); $(again back/draws.npz back/result.json back/recount.txt)"
