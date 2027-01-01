#!/bin/bash
# Stage 366's watcher, started from memory: setsid nohup bash -c "$(cat wait366.sh)" wait366.sh. Waits for the job's last line, copies the group results back after a check for
# subject IDs, and stops. It submits and deletes nothing.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage366
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
cd "$S" || exit 1
last=""
for _ in $(seq 720); do
    last=$(remote "tail -n 1 $A/logs/stage366.log 2> /dev/null" | tr -d '\000' | cut -c1-200)
    case "$last" in *"SCORING DONE"* | *"SCORING FAILED"*) break ;; esac
    sleep 60
done
say "scoring: $last"
back=$(mktemp -d "$S/back.XXXX")
mkdir "$back/parts"
for f in stage366/result.json stage366/rules.txt logs/stage366.log; do
    n=$(remote "test -s $A/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $A/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "aicheadnode:$A/$f" "$back/" || say "not copied: $f ($n)"
done
scp -q -o BatchMode=yes "aicheadnode:$A/stage366/parts/bias_*.npz" "$back/parts/" && say "parts: $(ls "$back/parts" | wc -l)"
say "wait366.sh done; results in $back"
