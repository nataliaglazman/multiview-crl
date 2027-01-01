#!/bin/bash
# Part 1 of stage 486 inside burden-s355-recount2, a job of Natalia's that is up and idle. Natalia, 31 Dec 2026: "yes", on the question quoted in RULES.md. Starts it once, waits, brings back group results only.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
JOB=burden-s355-recount2 LOG=stage486.log
exec 9> lock_part1; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
mkdir -p back
if [ "${1:-}" != again ]; then
    remote "mkdir -p $R/stage486" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' frozen.sha256) frozen.sha256 "$HOST:$R/stage486/" < /dev/null || { say "copy failed"; exit 1; }
    out=$(remote "timeout 60 runai training standard exec $JOB --project nglazman -- bash $REPO/$D/stage486/start486.sh" < /dev/null 2>&1); say "$(tail -n 1 <<< "$out" | cut -c1-200)"
    grep -q '^started in' <<< "$out" || exit 1
fi
shown=0
for ((n = 0; n < 400; n++)); do
    log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-300)
    now=$(grep -c . <<< "$log"); [ "$now" -gt "$shown" ] && [ -n "$log" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
    case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break ;; *"JOB FAILED"*) end=1; break ;; esac
    sleep 8
done
for f in stage486/answer.txt stage486/answer.json stage486/made.json stage486/recount.txt logs/$LOG; do
    k=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/${f##*/}" < /dev/null || say "not copied: $f (${k:-missing})"
done
say "WATCHER DONE, ${end:-no} end"
[ "${end:-1}" = 0 ]
