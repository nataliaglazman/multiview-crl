#!/bin/bash
# Stage 384's watcher, started from memory: submits the three approved jobs, each once and only after the one before it ended well (GPU export, CPU reading, CPU bias if a question passed), waits for
# each job's own last line, brings back group results. It never submits a job a second time. DRY=1 in front: every check, no copy, no submission.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage384 N=/data/natalia/public_nets_stage384/networks
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c rules.sha256 > /dev/null || { say "the frozen rules changed"; exit 1; }
sha256sum -c tested.sha256 > /dev/null || { say "a file changed after the rehearsal"; exit 1; }
answers() { jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs"; }
send() { # NAME LOG RESOURCES SCRIPT
    grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    answers || { say "Run:ai does not answer (login expired?): $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$1 " <<< "$jobs" && { say "$1 exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$2 && echo there || echo none")" = none ] || { say "$2 exists or the cluster does not answer: stop"; exit 1; }
    cmd="runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $3 --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage384/$4 >> $D/adni/logs/$2 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    out=$(remote "$cmd" 2>&1) || { say "Run:ai refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$1" >> submitted.txt; say "submitted $1: $(tail -n 1 <<< "$out" | cut -c1-160)"
}
ended() { # LOG MINUTES
    [ -n "${DRY:-}" ] && return 0
    for ((n = 0; n < $2 * 2; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep 30
    done
    say "$1: no end after $2 minutes"; return 1
}
fetch() { # FILE under adni
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" back/ || say "not copied: $1 (${n:-missing})"
}
mkdir -p back
if ! grep -q . submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage384 -o -e $R/adni/stage384 && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage384 $R/adni/stage384 $R/stage384/networks" || exit 1
        for f in rules_frozen.md export384.py nets384.py read384.py recount384.py job_export384.sh job_read384.sh job_bias384.sh $N/{om_simclr.pt,om_voco.pt,om_mae.pt,om_s3d.pt,parity384.json}; do
            to=$R/stage384/$([[ $f == /* ]] && echo networks/)$(basename "$f")
            scp -q -o BatchMode=yes "$f" "$HOST:$to" && [ "$(remote "sha256sum $to" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
        done
        say "files copied and checked"
    fi
fi
if ! grep -qxF burden-s384-export2 submitted.txt; then  # the restart: the corrected files go over the first ones, whose copies are kept beside them
    [ "$(remote "tail -n 1 $R/adni/logs/stage384_export.log" | grep -c 'JOB FAILED: export: STOP: G2')" = 1 ] || { say "the first GPU job did not end at G2: stop"; exit 1; }
    if [ -z "${DRY:-}" ]; then
        remote "mkdir -p $R/stage384/first_try && cp -n $R/stage384/*.py $R/stage384/*.sh $R/stage384/first_try/ && cp -n $R/adni/stage384/logs/export.log $R/adni/stage384/logs/export_first.log" || exit 1
        for f in export384.py nets384.py read384.py recount384.py job_export384.sh job_read384.sh job_bias384.sh; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage384/$f" && [ "$(remote "sha256sum $R/stage384/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
        done
        say "corrected files copied and checked"
    fi
fi
send burden-s384-export2 stage384_export2.log "$GPU" job_export384.sh
ended stage384_export2.log 1440 || { fetch logs/stage384_export2.log; fetch stage384/logs/export.log; say "WATCHER STOPS: the GPU job"; exit 1; }
[ -n "${DRY:-}" ] || { fetch stage384/report.json; fetch stage384/logs/export.log; }
send burden-s384-read stage384_read.log "$CPU" job_read384.sh
ended stage384_read.log 1440 || { fetch logs/stage384_read.log; fetch stage384/gates.json; say "WATCHER STOPS: the reading job"; exit 1; }
[ -n "${DRY:-}" ] || { for f in stage384/{gates,result,again}.json stage384/rule.txt logs/stage384_read.log; do fetch $f; done; python3 -c "import json,sys; sys.exit(not json.load(open('back/result.json'))['passed'])" || { say "no question passed: the bias job is not run. WATCHER DONE"; exit 0; }; }
send burden-s384-bias stage384_bias.log "$CPU" job_bias384.sh
ended stage384_bias.log 1440 || { fetch logs/stage384_bias.log; say "WATCHER STOPS: the bias job"; exit 1; }
[ -n "${DRY:-}" ] || { fetch stage384/bias.json; fetch logs/stage384_bias.log; }
say "WATCHER DONE"
