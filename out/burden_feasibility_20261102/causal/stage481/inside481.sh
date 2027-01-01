#!/bin/bash
# Stage 481's scoring inside burden-s355-recount2, a job of Natalia's that was up and idle, because the cluster took no new jobs. Natalia, 31 Dec 2026: "sure", on the question
# "Do you want me to run the stage 481 scoring now inside your leftover cluster job burden-s355-recount2, instead of waiting for the cluster to take new jobs?"   Starts it once, waits, brings back group results only.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
JOB=burden-s355-recount2 LOG=stage481_net.log
exec 9> lock_net; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
grep -qxF burden-s481-read submitted.txt && { say "the scoring was sent as a job of its own already: stop"; exit 1; }
if [ "${1:-}" != again ]; then
    scp -q -o BatchMode=yes start_inside.sh "$HOST:$R/stage481/" < /dev/null || { say "copy failed"; exit 1; }
    out=$(remote "timeout 60 runai training standard exec $JOB --project nglazman -- bash $REPO/$D/stage481/start_inside.sh" < /dev/null 2>&1); say "$(tail -n 1 <<< "$out" | cut -c1-200)"
    grep -q '^started in' <<< "$out" || exit 1
fi
shown=0
for ((n = 0; n < 720; n++)); do
    log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-300)
    now=$(grep -c . <<< "$log"); [ "$now" -gt "$shown" ] && [ -n "$log" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
    case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break ;; *"JOB FAILED"*) end=1; break ;; esac
    sleep 10
done
for f in stage481/net.txt stage481/net.json stage481/recount_net.txt logs/$LOG; do
    k=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/${f##*/}" < /dev/null || say "not copied: $f (${k:-missing})"
done
say "WATCHER DONE, ${end:-no} end"
[ "${end:-1}" = 0 ]
