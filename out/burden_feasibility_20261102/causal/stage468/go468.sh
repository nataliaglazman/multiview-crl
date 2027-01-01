#!/bin/bash
# Stage 468's watcher: copies the frozen files; sends the two trainings once each, behind stages 443 and 464; then the scoring; brings back group results.   DRY=1 in front: checks only.
# Turn: stage 443's twelve networks have ended; stage 464's three trainings have been sent and each has a card or has ended (or its watcher has stopped); no job of the project waits for a card.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage468; cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "not frozen, or a frozen file changed"; exit 1; }
FILES="NOTES.md warm.py local468.py whole468.py after468.py job_train468.sh score468.py job_score468.sh"
jobs() { remote "runai training standard list --project nglazman 2>&1" < /dev/null; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 list out; shift 3
    grep -qxF "$name" submitted.txt 2> /dev/null && return 0
    list=$(jobs) && grep -q Workload <<< "$list" || { say "Run:ai does not answer"; return 1; }
    grep -q "$name " <<< "$list" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "$log exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage468/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200); command: $cmd"; exit 1; }
    echo "$name" >> submitted.txt; say "submitted $name"
}
turn() {
    [ -n "${DRY:-}" ] && return 0
    local n list ended why said="" sent running
    for ((n = 0; n < 4320; n++)); do
        why=""; list=$(jobs)
        ended=$(remote "cd $R/adni/logs; s=0; for f in stage443_small_c*_s*.log stage443_one_c*_s*.log; do [ -e \$f ] && tail -n 1 \$f | grep -q 'JOB DONE\|JOB FAILED' && s=\$((s + 1)); done; for f in stage464_s42.log stage464_s1.log stage464_s2.log; do [ -e \$f ] && s=\$((s + 100)); done; echo \$s" < /dev/null | tr -dc 0-9)
        sent=$(grep -c '^burden-s464-net-s' ../stage464/submitted.txt 2> /dev/null)
        if ! grep -q Workload <<< "$list" || [ -z "$ended" ]; then why="the cluster does not answer"
        elif [ $((ended % 100)) -lt 12 ]; then why="stage 443: $((ended % 100)) of 12 ended"
        elif { [ "${sent:-0}" -lt 3 ] || [ $((ended / 100)) -lt 3 ]; } && ! tail -n 1 ../stage464/watch.log | grep -q "WATCHER STOPS"; then why="stage 464: ${sent:-0} of 3 sent, $((ended / 100)) of 3 started"
        elif grep -qi "pending\|initializing" <<< "$list"; then why="another job waits for a card"; fi
        [ -z "$why" ] && return 0
        [ "$why" = "$said" ] || { say "waiting: $why"; said=$why; }
        sleep 120
    done
    say "WATCHER STOPS: no turn for days"; exit 1
}
ended() { # LOG
    local n last
    [ -n "${DRY:-}" ] && return 0
    for ((n = 0; n < 2880; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-500)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep 60
    done
    say "$1: no end after two days"; return 1
}
fetch() { # FILE under adni/stage468
    local n; n=$(remote "test -s $R/adni/stage468/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage468/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage468/$1" back/ < /dev/null || say "not copied: $1 (${n:-missing})"
}
mkdir -p back
others=$(sed -n 's/^for pair in \(.*\); do$/\1/p' job_train468.sh | tr ' ' '\n' | grep -v '^stage468/')
theirs=$(remote "cd $R && sha256sum $(sed 's/:.*//' <<< "$others" | tr '\n' ' ')" < /dev/null | awk '{print $2 ":" substr($1, 1, 12)}')
[ -n "$theirs" ] && [ "$(sort <<< "$others")" = "$(sort <<< "$theirs")" ] || { say "a program on the cluster is not the checked one"; exit 1; }
bad=$(remote "cd $REPO && D=$D A=$D/adni; $(grep '^check \$' job_score468.sh | grep -v '\$H/' | sed 's/^check \(.*\) \(.*\)$/[ "$(sha256sum \1 | cut -c1-12)" = \2 ] || echo \1;/' | tr '\n' ' ') test -s \$A/stage420/style/s42.npz || echo style" < /dev/null) || bad="no answer"
[ -z "$bad" ] || { say "not as checked on the cluster: $(tr '\n' ' ' <<< "$bad" | cut -c1-300)"; exit 1; }
say "the cluster's programs and tables are the checked ones"
if [ ! -s submitted.txt ] && [ -z "${DRY:-}" ] && [ ! -e copied.txt ]; then
    [ "$(remote "ls -d $R/adni/runs/*style468* $R/adni/runs/*own468* > /dev/null 2>&1 || test -e $R/stage468 -o -e $R/adni/stage468 && echo there || echo none" < /dev/null)" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage468 $R/adni/stage468" < /dev/null || exit 1
    for f in $FILES; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage468/$f" < /dev/null && [ "$(remote "sha256sum $R/stage468/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    date > copied.txt; say "files copied and checked"
fi
for a in S R; do grep -qxF "burden-s468-${a,,}" submitted.txt 2> /dev/null || { turn; until send "burden-s468-${a,,}" "stage468_$a.log" "$GPU" job_train468.sh $a; do sleep 120; done; }; done
good=1; for a in S R; do ended stage468_$a.log || good=0; [ -n "${DRY:-}" ] || fetch curves/$a.json; done
[ $good = 1 ] || { say "WATCHER STOPS: a training did not end well; nothing is read"; exit 1; }
until send burden-s468-score stage468_score.log "$CPU" job_score468.sh; do sleep 120; done
[ -n "${DRY:-}" ] && { say "DRY RUN PASSES"; exit 0; }
ended stage468_score.log || good=0
for f in score/result.json score/rule.txt score/draws.npz logs/score.log; do fetch $f; done
[ $good = 1 ] && /home/ng24/miniconda3/envs/monai_env/bin/python recount468.py back/draws.npz back/result.json && say "WATCHER DONE" || say "WATCHER STOPS: the scoring or its recount did not end well"
