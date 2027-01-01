#!/bin/bash
# Stage 406's watcher: copies the frozen files, submits the GPU job once, after it ended well the reading job once, and only if question 1 HOLDS and the second program agrees the bias job once;
# brings back group results. Never submits a job twice. DRY=1 in front: checks only.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage406
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
send() { # NAME LOG RESOURCES SCRIPT
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { say "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$1 " <<< "$jobs" && { say "$1 exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$2 && echo there || echo none" < /dev/null)" = none ] || { say "$2 exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $3 --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage406/$4 >> $D/adni/logs/$2 2>&1\""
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
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" back/ < /dev/null || say "not copied: $1 (${n:-missing})"
}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
mkdir -p back
if ! grep -q . submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage406 -o -e $R/adni/stage406 && echo there || echo none" < /dev/null)" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage406 $R/adni/stage406" < /dev/null || exit 1
        for f in rules_frozen.md export406.py read406.py job_export406.sh job_read406.sh job_bias406.sh; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage406/$f" < /dev/null && [ "$(remote "sha256sum $R/stage406/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
        done
        say "files copied and checked"
    fi
fi
send burden-s406-export stage406_export.log "$GPU" job_export406.sh
ended stage406_export.log || { fetch logs/stage406_export.log; fetch stage406/logs/export.log; say "WATCHER STOPS: the GPU job"; exit 1; }
[ -n "${DRY:-}" ] || { fetch stage406/report.json; fetch stage406/logs/export.log; }
send burden-s406-read stage406_read.log "$CPU" job_read406.sh
ended stage406_read.log || { fetch logs/stage406_read.log; fetch stage406/gate.json; say "WATCHER STOPS: the reading job"; exit 1; }
[ -n "${DRY:-}" ] && { send burden-s406-bias stage406_bias.log "$CPU" job_bias406.sh; exit 0; }
for f in stage406/{gate,result}.json stage406/draws.npz stage406/rule.txt stage406/logs/{arms,result}.log logs/stage406_{export,read}.log; do fetch $f; done
"$PY" recount406.py reading back/draws.npz back/result.json > back/recount_reading.txt 2>&1 || { say "WATCHER STOPS: the second program does not agree"; exit 1; }
say "READING DONE: $(tail -n 1 back/result.log); $(tail -n 1 back/recount_reading.txt)"
[ "$(tail -n 1 back/result.log)" = "RESULT HOLDS" ] || { say "WATCHER DONE: no bias job, question 1 does not hold"; exit 0; }
send burden-s406-bias stage406_bias.log "$CPU" job_bias406.sh
ended stage406_bias.log || { fetch logs/stage406_bias.log; say "WATCHER STOPS: the bias job"; exit 1; }
for f in stage406/bias.json stage406/bias_draws.npz stage406/bias.txt stage406/logs/{bias,biasresult}.log logs/stage406_bias.log; do fetch $f; done
"$PY" recount406.py bias back/bias_draws.npz back/bias.json > back/recount_bias.txt 2>&1 || { say "WATCHER STOPS: the second program does not agree on the bias"; exit 1; }
say "WATCHER DONE: $(tail -n 1 back/recount_bias.txt)"
