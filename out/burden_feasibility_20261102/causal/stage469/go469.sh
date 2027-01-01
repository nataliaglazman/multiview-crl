#!/bin/bash
# Stage 469's watcher (only after Natalia's own yes, kept in approved.txt): copies the frozen files, submits the GPU job once, after it ended well the scoring job once; brings back group results.
# Never submits a job twice by itself. After a crash, and only then: TRY=2 bash go469.sh (new job and log names; finished pieces are kept). DRY=1 in front: checks only.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage469 T=${TRY:+-try$TRY}
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
grep -q '^Natalia, 30 Dec 2026.*"yes"' approved.txt 2> /dev/null || [ -n "${DRY:-}" ] || { say "no approval in approved.txt"; exit 1; }
[ -s frozen.sha256 ] && sha256sum -c --quiet frozen.sha256 || { say "not frozen, or a frozen file changed"; exit 1; }
send() { # NAME LOG RESOURCES SCRIPT
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { say "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$1 " <<< "$jobs" && { say "$1 exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$2 && echo there || echo none" < /dev/null)" = none ] || { say "$2 exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $3 --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage469/$4 >> $D/adni/logs/$2 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$1" >> submitted.txt; say "submitted $1: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
ended() { # LOG
    [ -n "${DRY:-}" ] && return 0
    for ((n = 0; n < 2400; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-400)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep 30
    done
    say "$1: no end after 20 hours"; return 1
}
fetch() { # FILE under adni
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" back/ < /dev/null || say "not copied: $1 (${n:-missing})"
}
mkdir -p back
if ! grep -q . submitted.txt 2> /dev/null && [ -z "${DRY:-}" ]; then
    [ "$(remote "test -e $R/stage469 -o -e $R/adni/stage469 && echo there || echo none" < /dev/null)" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage469 $R/adni/stage469" < /dev/null || exit 1
    for f in NOTES.md netlist.py export463.py score463.py recount463.py job_export469.sh job_score469.sh; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage469/$f" < /dev/null && [ "$(remote "sha256sum $R/stage469/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    say "files copied and checked"
fi
if [ -n "${DRY:-}" ] || ! grep -q "JOB DONE export" watch.log 2> /dev/null; then
    send burden-s469-export$T stage469_export$T.log "$GPU" job_export469.sh
    ended stage469_export$T.log || { fetch logs/stage469_export$T.log; say "WATCHER STOPS: the export"; exit 1; }
fi
send burden-s469-score$T stage469_score$T.log "$CPU" job_score469.sh
[ -n "${DRY:-}" ] && exit 0
good=1; ended stage469_score$T.log || good=0
for f in stage469/{report,known,way,result,bias}.json stage469/{draws,bias_draws}.npz stage469/{rule,bias}.txt stage469/measures.csv stage469/logs/{export,read,result,bias,biasresult,recount,recount_bias}.log logs/stage469_score$T.log; do fetch $f; done
[ $good = 1 ] && say "WATCHER DONE: everything ended well, the second program agrees" || say "WATCHER STOPS: the scoring did not end well; what is there was brought back"
