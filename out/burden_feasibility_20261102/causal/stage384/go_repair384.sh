#!/bin/bash
# Stage 384's repair (NOTES.md, "The repair"): sends one CPU job, once, and brings group results back. To be run by whoever holds Natalia's yes to it.
#   DRY=1 bash go_repair384.sh     every check, nothing copied or sent          bash go_repair384.sh     sends it, waits for its end (log: repair_wait.log)
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage384 NAME=burden-s384-repair LOG=stage384_repair.log
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*" | tee -a repair_wait.log; }
stop() { say "STOP: $*"; exit 1; }
exec 9> repair.lock; flock -n 9 || { echo "it is running already"; exit 1; }
sha256sum -c rules.sha256 > /dev/null || stop "the frozen rules changed"
sha256sum -c repair.sha256 > /dev/null || stop "a file changed after the rehearsal"
grep -qxF "$NAME" submitted.txt && stop "$NAME was sent before; it is never sent twice"
jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || stop "Run:ai does not answer (login expired?): $(tail -n 1 <<< "$jobs" | cut -c1-160)"
grep -q "$NAME " <<< "$jobs" && stop "$NAME exists already"
[ "$(remote "tail -n 1 $R/adni/logs/stage384_read.log" | grep -c 'JOB DONE reading')" = 1 ] || stop "the reading job did not end well"
[ "$(remote "test -e $R/adni/logs/$LOG && echo there || echo none")" = none ] || stop "$LOG exists, or the cluster does not answer"
cmd="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage384/job_repair384.sh >> $D/adni/logs/$LOG 2>&1\""
[ -n "${DRY:-}" ] && { echo "all checks pass; would send: $cmd"; exit 0; }
for f in repair384.py job_repair384.sh; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage384/$f" && [ "$(remote "sha256sum $R/stage384/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || stop "$f was not copied whole"
done
echo "$NAME" >> submitted.txt
out=$(remote "$cmd" 2>&1) || stop "Run:ai refused $NAME: $(tail -n 1 <<< "$out" | cut -c1-200)"
say "sent $NAME"
for ((n = 0; n < 720; n++)); do
    last=$(remote "tail -n 1 $R/adni/logs/$LOG 2> /dev/null" | tr -d '\000' | cut -c1-300)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) break ;; esac
    sleep 20
done
say "$last"
case "$last" in *"JOB DONE"*) files="stage384/again2.json stage384/result2.json logs/$LOG" ;; *) files="logs/$LOG" ;; esac
for f in $files; do
    n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" back/ || say "not brought back: $f (${n:-missing})"
done
say "END"
