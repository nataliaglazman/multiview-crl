#!/bin/bash
# Stage 369: watcher, started from memory by submit_s365.sh: waits for the job's last line, then copies the group results back (each checked for subject
# IDs). Read-only on the cluster.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage369
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
old= since=$(date +%s)
while true; do
    now=$(remote "cd $R/adni; echo \"starts \$(grep -c 'hippocampus check, on' logs/stage369.log); \$(tail -n 1 stage369/logs/run.log 2> /dev/null | cut -c1-80); \$(tail -n 1 logs/stage369.log | cut -c1-200)\"" 2> /dev/null)
    if [ -n "$now" ] && [ "$now" != "$old" ]; then say "$now"; old=$now since=$(date +%s); fi
    case "$now" in *"HIPPOCAMPUS DONE"*) break ;; *"HIPPOCAMPUS FAILED"*) exit 1 ;; esac
    [ $(($(date +%s) - since)) -gt 7200 ] && { say "NO CHANGE for 2 hours; the job may be waiting for a node or gone"; exit 1; }
    sleep 20
done
mkdir -p "$S/out/logs"
for f in stage369/result.json stage369/rule.txt stage369/count.txt stage369/logs/load.log stage369/logs/run.log stage369/logs/count.log logs/stage369.log; do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=$S/out/logs/ ;; *) to=$S/out/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
