#!/bin/bash
# Stage 500 inside burden-s355-recount2, a job of Natalia's that is up and idle; processors only. Starts it once, waits, brings back group results only.   DRY=1 in front: looks only; "again" behind: watches one that has begun
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
JOB=burden-s355-recount2 LOG=stage500_check.log
exec 9> lock_check; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
mkdir -p back
need="stage476/frozen.sha256 stage481/frozen.sha256 stage486/frozen.sha256 stage487/frozen.sha256 stage492/frozen.sha256 stage418u/frozen_u.sha256 stage330/maps330.npz adni/stage481/asked_B.npz adni/stage481/pull.json adni/stage481/net.json adni/stage481/local/set_asked.npz adni/stage476/local/set_F.npz adni/stage476/local/set_F2.npz adni/stage418u/local/people.npz adni/stage418u/local/own.npz adni/stage384/ids.npy adni/bank_n4_96/train_t1.npy adni/bank_n4_96/test_flair.npy adni/stage492/local/trips/NP42_4.npz"
if [ "${1:-}" != again ]; then
    missing=$(remote "cd $R; for f in $need; do [ -s \$f ] || echo \$f; done; ls -d stage500 adni/stage500 adni/logs/stage500* 2> /dev/null | sed 's/^/ALREADY THERE: /'" < /dev/null) || { say "the cluster does not answer"; exit 1; }
    [ -z "$missing" ] || { say "missing, or there already: $missing"; exit 1; }
    [ -z "${DRY:-}" ] || { say "DRY: everything is there"; exit 0; }
    remote "mkdir $R/stage500 $R/adni/stage500" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' frozen.sha256) frozen.sha256 "$HOST:$R/stage500/" < /dev/null && remote "cd $R/stage500 && sha256sum -c --quiet frozen.sha256" < /dev/null || { say "copy failed"; exit 1; }
    out=$(remote "timeout 60 runai training standard exec $JOB --project nglazman -- bash $REPO/$D/stage500/start500.sh" < /dev/null 2>&1); say "$(tail -n 1 <<< "$out" | cut -c1-200)"
    grep -q '^started in' <<< "$out" || exit 1
fi
shown=0
for ((n = 0; n < 900; n++)); do
    log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-300)
    now=$(grep -c . <<< "$log"); [ "$now" -gt "$shown" ] && [ -n "$log" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
    case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break ;; *"JOB FAILED"*) end=1; break ;; esac
    sleep 8
done
for f in answer.txt answer.json made_numbers.json made_lists.json recount.txt recount_lists.json; do
    k=$(remote "test -s $R/adni/stage500/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage500/$f" < /dev/null)
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage500/$f" back/ < /dev/null || say "not copied: $f (${k:-missing})"
done
[ "$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/logs/$LOG" < /dev/null)" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/logs/$LOG" back/ < /dev/null
say "WATCHER DONE, ${end:-no} end"
[ "${end:-1}" = 0 ]
