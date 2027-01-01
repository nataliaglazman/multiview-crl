#!/bin/bash
# Stage 371, Part B's watcher, started from memory: setsid nohup bash -c "$(cat wait371b.sh)" wait371b.sh. Waits for the job's last line, copies the group results back after a check for
# subject IDs, and stops. The part files stay on the cluster. It submits and deletes nothing.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage371
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
cd "$S" || exit 1
last=""
for _ in $(seq 1440); do
    last=$(remote "tail -n 1 $A/logs/stage371b.log 2> /dev/null" | tr -d '\000' | cut -c1-200)
    case "$last" in *"PART B DONE"* | *"PART B FAILED"*) break ;; esac
    sleep 60
done
say "job: $last"
back=$(mktemp -d "$S/backb.XXXX")
for f in stage371b/partb.json stage371b/partb.txt stage371b/checks.json logs/stage371b.log stage371b/logs/join.log stage371b/logs/gate.log; do
    n=$(remote "test -s $A/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $A/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "aicheadnode:$A/$f" "$back/" || say "not copied: $f ($n)"
done
say "wait371b.sh done; results in $back"
