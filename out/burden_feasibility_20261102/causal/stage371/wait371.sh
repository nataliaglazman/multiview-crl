#!/bin/bash
# Stage 371's watcher, started from memory: setsid nohup bash -c "$(cat wait371.sh)" wait371.sh. Waits for the job's last line, copies the group results back after a check for
# subject IDs, and stops. The part files (1,001 resamples) stay on the cluster. It submits and deletes nothing.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage371
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
cd "$S" || exit 1
last=""
for _ in $(seq 1440); do
    last=$(remote "tail -n 1 $A/logs/stage371.log 2> /dev/null" | tr -d '\000' | cut -c1-200)
    case "$last" in *"ALL 253 DONE"* | *"ALL 253 FAILED"*) break ;; esac
    sleep 60
done
say "job: $last"
back=$(mktemp -d "$S/back.XXXX")
for f in stage371/result.json stage371/gates.json stage371/rule.txt logs/stage371.log stage371/logs/join.log stage371/logs/recount.log stage371/logs/twins.log; do
    n=$(remote "test -s $A/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $A/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "aicheadnode:$A/$f" "$back/" || say "not copied: $f ($n)"
done
say "wait371.sh done; results in $back"
