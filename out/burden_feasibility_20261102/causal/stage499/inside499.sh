#!/bin/bash
# Stage 499 inside burden-s355-recount2, a job of Natalia's that is up and idle (approval: RULES.md). Starts it once, waits, brings back group results only.   bash inside499.sh [again | watch]
# again: starts it once more after JOB FAILED, once the cause is understood (finished pieces are kept). watch: only waits, and brings back the results.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
HOW=${1:-} JOB=burden-s355-recount2 LOG=stage499.log
case "$HOW" in "" | again | watch) ;; *) say "again, watch or nothing"; exit 1 ;; esac
exec 9> lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed, or the stage is not frozen"; exit 1; }
mkdir -p back
old=0   # lines of the log that an earlier start wrote
if [ "$HOW" != watch ]; then
    old=$(remote "grep -c . $R/adni/logs/$LOG 2> /dev/null" < /dev/null); old=${old:-0}
    remote "mkdir -p $R/stage499" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' frozen.sha256) frozen.sha256 "$HOST:$R/stage499/" < /dev/null || { say "copy failed"; exit 1; }
    out=$(remote "timeout 60 runai training standard exec $JOB --project nglazman -- bash $REPO/$D/stage499/start499.sh $HOW" < /dev/null 2>&1); say "$(tail -n 1 <<< "$out" | cut -c1-200)"
    grep -q '^started in' <<< "$out" || { say "no answer from the job, or not started. Look at $R/adni/logs/$LOG: if it grows, it runs: bash inside499.sh watch"; exit 1; }
fi
shown=$old
for ((n = 0; n < 600; n++)); do
    log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-600)
    now=$(grep -c . <<< "$log"); [ "$now" -gt "$shown" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
    [ "$now" -gt "$old" ] && case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break ;; *"JOB FAILED"*) end=1; break ;; esac
    sleep 8
done
for f in stage499/gate.json stage499/answer.txt stage499/answer.json stage499/strength.json stage499/logs/recount.log logs/$LOG; do
    k=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' $R/adni/$f" < /dev/null)
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/${f##*/}" < /dev/null || say "not copied: $f (${k:-missing})"
done
say "WATCHER DONE, ${end:-no} end"
[ "${end:-1}" = 0 ]
