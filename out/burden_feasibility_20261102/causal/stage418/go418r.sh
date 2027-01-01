#!/bin/bash
# Stage 418, attempt K on the 253 real measures (RULES_R.md): copies the frozen files, sends the one processor job once, waits, brings back group results. DRY=1 in front: checks only.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
CPU="$CPU --exclude-node dgxa100-c"   # 29 Dec: programs stand still there, 97% of the time waiting for memory
say() { echo "$(date -u '+%F %H:%M:%S') GMT $*"; }
exec 9> watcher_r.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen_r.sha256 || { say "a frozen file changed"; exit 1; }
NAME=burden-s418-random LOG=stage418r.log
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { say "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$NAME " <<< "$jobs" && { say "$NAME exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/adni/logs/$LOG -o -e $R/stage418r -o -e $R/adni/stage418r && echo there || echo none" < /dev/null)" = none ] || { say "a cluster folder or log exists, or no answer: stop"; exit 1; }
    cmd="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418r/job418r.sh >> $D/adni/logs/$LOG 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would send: $cmd"; exit 0; }
    remote "mkdir $R/stage418r $R/adni/stage418r" < /dev/null || exit 1
    for f in RULES_R.md random418.py detail192.py local418.py real_k418.py levels_real418.py levels418.py one418.py look418.py predict418.py groups419.json job418r.sh frozen_r.sha256; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage418r/$f" < /dev/null && [ "$(remote "sha256sum $R/stage418r/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    echo $NAME >> submitted.txt   # before the send: a send that breaks off is looked at by hand, never repeated
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused it: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    say "SENT $NAME: $(tail -n 1 <<< "$out" | cut -c1-160)"
fi
for ((n = 0; n < 2400; n++)); do
    last=$(remote "tail -n 1 $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-400)
    [ "$last" != "${was:-}" ] && { say "$last"; was=$last; }
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) break ;; esac
    sleep 30
done
mkdir -p back_r
for f in logs/$LOG stage418r/result.{txt,json} stage418r/logs/{sets,reads,bias,result}.log; do
    n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" back_r/ < /dev/null || say "not copied: $f (${n:-missing})"
done
say "WATCHER DONE"
