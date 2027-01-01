#!/bin/bash
# Stage 464's watcher (only after Natalia's own yes, kept in approved.txt, and after the project assistant's go, kept in go_now.txt): copies the frozen files; submits the three trainings once each, not before
# all twelve networks of stage 443 have ended and not while another job of the project waits for a card; then the ADNI scoring, the AMIGO export and the AMIGO scoring, once each; brings back group results.
# Never submits a job twice by itself. After a crash, and only then: TRY=2 ONLY=NAME bash go464.sh (NAME: net-s42, net-s1, net-s2, adni, export or score; finished pieces are kept). DRY=1 in front: checks only.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage464 
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
grep -q "^Natalia.*Both tests" approved.txt 2> /dev/null || [ -n "${DRY:-}" ] || { say "no approval in approved.txt"; exit 1; }
[ -s go_now.txt ] || [ -n "${DRY:-}" ] || { say "the project's assistant has not said go"; exit 1; }
[ -s frozen.sha256 ] && sha256sum -c --quiet frozen.sha256 || { say "not frozen, or a frozen file changed"; exit 1; }
[ -z "${TRY:-}" ] || [ -n "${ONLY:-}" ] || { say "TRY needs ONLY"; exit 1; }
named() { [ -n "${TRY:-}" ] && [ "$ONLY" = "$1" ] && echo "-try$TRY"; [ -s "tried_$1.txt" ] && [ "${ONLY:-}" != "$1" ] && cat "tried_$1.txt"; return 0; }  # the ending of a job's name after a crash; remembered
send() { # WHICH LOG RESOURCES SCRIPT...
    local which=$1 log=$2 needs=$3 end; end=$(named "$1"); shift 3
    [ -n "${TRY:-}" ] && [ "$ONLY" = "$which" ] && [ -z "${DRY:-}" ] && echo "$end" > "tried_$which.txt"
    set -- "burden-s464-$which$end" "${log%.log}$end.log" "$needs" "$*"
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { say "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$1 " <<< "$jobs" && { say "$1 exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$2 && echo there || echo none" < /dev/null)" = none ] || { say "$2 exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $3 --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage464/$4 >> $D/adni/logs/$2 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$1" >> submitted.txt; say "submitted $1: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
ended() { # WHICH LOG
    set -- "${2%.log}$(named "$1").log"
    [ -n "${DRY:-}" ] && return 0
    for ((n = 0; n < 8640; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-400)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep 30
    done
    say "$1: no end after 72 hours"; return 1
}
fetch() { # FILE under adni
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" back/ < /dev/null || say "not copied: $1 (${n:-missing})"
}
mkdir -p back
if ! grep -q . submitted.txt 2> /dev/null && [ -z "${DRY:-}" ]; then
    [ "$(remote "ls -d $R/adni/runs/*unmoved256w4_c512_20k_j3_aeenc5* > /dev/null 2>&1 || test -e $R/stage464 -o -e $R/adni/stage464 && echo there || echo none" < /dev/null)" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage464 $R/adni/stage464" < /dev/null || exit 1
    for f in NOTES.md local464.py warm.py whole464.py job_train464.sh read464.py job_adni464.sh netlist.py export463.py score463.py recount463.py job_export464.sh job_score464.sh; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage464/$f" < /dev/null && [ "$(remote "sha256sum $R/stage464/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    say "files copied and checked"
fi
turn() { # waits until stage 443's twelve networks have ended (well or not) and no job of the project waits for a card
    [ -n "${DRY:-}" ] && return 0
    local n list state said="" why
    for ((n = 0; n < 8640; n++)); do
        state=$(remote "cd $R/adni/logs; s=0; for f in stage443_small_c*_s*.log stage443_one_c*_s*.log; do [ -e \$f ] && tail -n 1 \$f | grep -q 'JOB DONE\|JOB FAILED' && s=\$((s + 1)); done; echo \$s ended" < /dev/null | tr -d '\000'); list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null)
        why=""
        [ "$state" = "12 ended" ] || why="stage 443: ${state:-no answer}"
        grep -q Workload <<< "$list" || why="Run:ai does not answer"
        [ -n "$why" ] || ! grep -q Pending <<< "$list" || why="another job waits for a card"
        [ -z "$why" ] && return 0
        [ "$why" = "$said" ] || { say "$why"; said=$why; }
        sleep 60
    done
    say "WATCHER STOPS: no turn for days"; exit 1
}
mine() { grep -qxF "burden-s464-$1$(named "$1")" submitted.txt 2> /dev/null; }
for s in 42 1 2; do mine net-s$s || { turn; send net-s$s stage464_s$s.log "$GPU" job_train464.sh $s; }; done
good=1; for s in 42 1 2; do ended net-s$s stage464_s$s.log || good=0; done
for s in 42 1 2; do for f in curves/s$s.json share_s$s.json repeat_s$s.json; do [ -n "${DRY:-}" ] || fetch stage464/$f; done; done
[ $good = 1 ] || { say "WATCHER STOPS: a training did not end well; nothing is read"; exit 1; }
send adni stage464_adni.log "$CPU" job_adni464.sh
send export stage464_export.log "$GPU" job_export464.sh
ended export stage464_export.log || { fetch logs/stage464_export.log; say "WATCHER STOPS: the export"; exit 1; }
send score stage464_score.log "$CPU" job_score464.sh
[ -n "${DRY:-}" ] && { say "DRY RUN PASSES"; exit 0; }
mkdir -p back/adni_read; ended adni stage464_adni.log || good=0
for f in result.json gate.json bias.json draws.npz bias_draws.npz rule.txt bias.txt; do fetch stage464/adni_read/$f; mv back/$f back/adni_read/ 2> /dev/null; done
/home/ng24/miniconda3/envs/monai_env/bin/python recount464.py back/adni_read/draws.npz back/adni_read/result.json > back/adni_read/recount.txt 2>&1 || { say "ADNI: THE SECOND PROGRAM DOES NOT AGREE"; good=0; }
ended score stage464_score.log || good=0
for f in stage464/{report,known,way,result,bias}.json stage464/{draws,bias_draws}.npz stage464/{rule,bias}.txt stage464/measures.csv stage464/logs/{export,read,result,bias,biasresult,recount,recount_bias}.log logs/stage464_score$(named score).log; do fetch $f; done
[ $good = 1 ] && say "WATCHER DONE: everything ended well, the second program agrees" || say "WATCHER STOPS: the scoring did not end well; what is there was brought back"
