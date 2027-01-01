#!/bin/bash
# Stage 443's watcher: copies the frozen files, submits each job once, never one twice; brings back group results and recounts. DRY=1 in front: checks only.   bash go443.sh
# First the rehearsal with the saved codes, then twelve 1 mm networks, then the comparison. No network is sent before the rehearsal has passed, before all networks of stages 438 and 430 have been sent, while any job of
# the project waits for a graphics card, or when 90 GPU hours could be passed. At most four at a time. Nothing is sent before Natalia's yes stands in approved.txt.
set -uo pipefail
(($# == 0)) || { echo "put DRY=1 in front for a dry run"; exit 1; }
S=${S443_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage443}
cd "$S" || exit 1
source "${S443_RESOURCES:-$S/../stage368/resources.sh}"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
grep -q "^12 .*Natalia" approved.txt 2> /dev/null || { say "no approval in approved.txt"; exit 1; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
[ -s frozen.sha256 ] && sha256sum -c --quiet frozen.sha256 || { say "not frozen, or a frozen file changed"; exit 1; }
WAIT=${S443_WAIT:-60} HOURS=90 AT_ONCE=4 NETS=12
touch submitted.txt; mkdir -p back
jobs() { local x; x=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$x" && echo "$x"; }
room() { # waits until this disk has 1 GB free: a full disk cuts files off without a word
    local free said=""
    while free=$(df -BM --output=avail "$S" | tail -n 1 | tr -dc 0-9); [ "${free:-0}" -lt 1024 ]; do
        [ -n "$said" ] || { said=1; say "only ${free:-?} MB free on this machine's disk: waiting for 1 GB"; }
        sleep "$WAIT"
    done
}
send() { # NAME LOG RESOURCES SCRIPT...
    grep -qxF "$1" submitted.txt && return 0
    local list out there name=$1 log=$2 needs=$3 cmd; shift 3
    for _ in 1 2 3 4 5 6 7 8 9 10; do list=$(jobs) && break; sleep "$WAIT"; done
    [ -n "$list" ] || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)
    [ "$there" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    [[ $name != *-net-* ]] || [ "$(grep -c -- '-net-' submitted.txt)" -lt $NETS ] || { say "the $NETS networks are used up: stop"; exit 1; }
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage443/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    room
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
ALL=(); for s in 42 1 2; do ALL+=("small 1024 $s" "small 256 $s" "one 1024 $s"); done; for s in 42 1 2; do ALL+=("small 64 $s"); done  # the order of the notes
finished() { remote "cd $R/adni/logs; for f in stage443_small_c*_s*.log stage443_one_c*_s*.log; do [ -e \$f ] && tail -n 1 \$f | cut -c1-300 | sed \"s/^/\$f /\"; done; echo asked" < /dev/null | tr -d '\000'; }
before() { # all networks of stages 438 and 430 have been sent
    [ "$(remote "ls $R/adni/logs | grep -cE '^stage438_(t|ae)_[ab]_(42|1)\.log$'; ls $R/adni/logs | grep -cE '^stage430_(64|1024|avg|cell)_s(42|1|2)\.log$'" < /dev/null | tr '\n' ' ')" = "8 12 " ]
}
wait_turn() { # ALONE or NETWORK
    [ -n "${DRY:-}" ] && return 0
    local n list ends going waiting used turn
    for ((n = 0; n < 4320; n++)); do
        ends=$(finished); list=$(jobs)
        if [ -z "$list" ] || [[ $ends != *asked* ]]; then ((n % 20 == 0)) && say "the cluster does not answer"; sleep "$WAIT"; continue; fi
        grep "JOB FAILED" <<< "$ends" && { say "WATCHER STOPS: a network failed; those that were sent go on by themselves"; exit 1; }
        going=$(($(grep -c -- '-net-' submitted.txt) - $(grep -c "JOB DONE" <<< "$ends")))
        waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | tr '\n' ' ')
        used=$(remote "cat $R/adni/stage443/seconds_* 2> /dev/null" < /dev/null | awk '{s += $1} END {printf "%.2f", s / 3600}')
        turn=yes
        [ "$1" = ALONE ] || before || turn="stages 438 and 430 are not all sent"
        [ "$1" = ALONE ] || [ "$going" -lt $AT_ONCE ] || turn="$AT_ONCE under way"
        [ -z "$waiting" ] || turn="waiting for a card: $waiting"
        awk "BEGIN {exit !($used + 7.42 > $HOURS)}" && [ "$1" != ALONE ] && { say "WATCHER STOPS: $used GPU hours are used, another network could pass $HOURS"; exit 1; }
        [ "$turn" = yes ] && return 0
        ((n % 30 == 0)) && say "$going under way, $used GPU hours used; $turn"
        sleep "$WAIT"
    done
    say "WATCHER STOPS: no turn for 72 hours"; exit 1
}
ended() { # LOG
    [ -n "${DRY:-}" ] && return 0
    local n last
    for ((n = 0; n < 7200; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-400)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep "$WAIT"
    done
    say "$1: no end"; return 1
}
fetch() { # FILE under adni; group results only, whole files only
    [ -n "${DRY:-}" ] && return 0
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] || { say "not copied: $1 (${n:-missing})"; return 1; }
    room
    scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/${1##*/}" < /dev/null && [ "$(remote "sha256sum $R/adni/$1" < /dev/null | cut -c1-64)" = "$(sha256sum "back/${1##*/}" | cut -c1-64)" ] || say "not copied whole: $1"
}
FILES="NOTES.md check443.py export443.py read443.py job_first443.sh job_train443.sh job_score443.sh"
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
if ! [ -s copied.txt ]; then
    [ "$(remote "ls -d $R/stage443 $R/adni/stage443 2> /dev/null; ls $R/adni/runs | grep -E 'adni_n4_192_codebatch_predict0_(small256w4_c(64|128|256|1024)|c1024)_' | head -1; echo ok" < /dev/null)" = ok ] || { say "a folder is there, or the cluster does not answer: stop"; exit 1; }
    list=$( { grep -ohE '[a-z0-9_/]+\.[a-z0-9]+:[0-9a-f]{12}' job_first443.sh job_train443.sh; grep -ohE '(stage|adni/)[A-Za-z0-9_/.]+:[0-9a-f]{12}' job_first443.sh; grep '^check ' job_score443.sh | grep -v 'check \$H/' | sed 's#\$A/#adni/#; s#\$D/##; s#^check ##; s# #:#'; } | grep -v '^stage443/' | sort -u)
    bad=$(remote "cd $REPO; while IFS=: read -r f h; do case \$f in eval/*) g=\$f ;; *) g=$D/\$f ;; esac; [ \"\$(sha256sum \$g 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked" <<< "$list")
    [ "$bad" = checked ] || { say "not the checked files on the cluster: $(echo $bad | cut -c1-400)"; exit 1; }
    say "$(wc -l <<< "$list") files on the cluster are the checked ones"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage443" < /dev/null || exit 1
        for f in $FILES; do scp -q -o BatchMode=yes "$f" "$HOST:$R/stage443/$f" < /dev/null && [ "$(remote "sha256sum $R/stage443/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }; done
        date '+%F %T' > copied.txt; say "files copied and checked"
    fi
fi
grep -qxF burden-s443-first submitted.txt || wait_turn ALONE
send burden-s443-first stage443_first.log "$GPU" job_first443.sh
ended stage443_first.log || { fetch logs/stage443_first.log; say "WATCHER STOPS: the first job"; exit 1; }
fetch logs/stage443_first.log
for x in "${ALL[@]}"; do read -r k c s <<< "$x"
    grep -qxF "burden-s443-net-$k-c$c-s$s" submitted.txt && continue
    wait_turn NETWORK; send "burden-s443-net-$k-c$c-s$s" "stage443_${k}_c${c}_s$s.log" "$GPU" job_train443.sh "$k" "$c" "$s"
done
good=1; for x in "${ALL[@]}"; do read -r k c s <<< "$x"; ended "stage443_${k}_c${c}_s$s.log" || good=0; done
for x in "${ALL[@]}"; do read -r k c s <<< "$x"; fetch "logs/stage443_${k}_c${c}_s$s.log"; fetch "stage443/curves/${k}_c${c}_s$s.json"; done
[ $good = 1 ] || { say "WATCHER STOPS: a network failed; nothing is read"; exit 1; }
send burden-s443-compare stage443_compare.log "$CPU" job_score443.sh 12
[ -n "${DRY:-}" ] && { say "DRY RUN PASSES"; exit 0; }
ended stage443_compare.log || { fetch logs/stage443_compare.log; say "WATCHER STOPS: the comparison"; exit 1; }
for f in stage443/{result,bias,plot,gate}.json stage443/{draws,bias_draws}.npz stage443/{rule,bias}.txt stage443/measures.csv stage443/logs/{arms,result,bias,biasresult}.log logs/stage443_compare.log; do fetch $f; done
"$PY" recount443.py back/draws.npz back/result.json 12 > back/recount.txt 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }
say "WATCHER DONE: $(tail -n 1 back/result.log); $(tail -n 1 back/recount.txt)"
