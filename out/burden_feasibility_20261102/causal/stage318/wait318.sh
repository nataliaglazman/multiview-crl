#!/bin/bash
# Stage 318 watcher, started from memory by submit_s318.sh: waits for the job's last line, copies the group results back (each checked for
# subject IDs) and shows the rules. Read-only on the cluster. It trusts the job's own log, not Run:ai's list, which misreports states, and
# stops with a message if nothing on the cluster has changed for 25 minutes.
set -uo pipefail
S=${S318_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage318}  # a test sets S318_HOME
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
old= since=$(date +%s)
while true; do
    now=$(remote "cd $R/adni; echo \"starts \$(grep -c 'bias test on' logs/stage318.log), parts \$(ls stage318/parts 2> /dev/null | grep -c npz) of 15; \$(tail -n 1 logs/stage318.log | cut -c1-200)\"" 2> /dev/null)
    if [ -n "$now" ] && [ "$now" != "$old" ]; then say "$now"; old=$now since=$(date +%s); fi
    case "$now" in *"BIAS TEST DONE"*) break ;; *"BIAS TEST FAILED"*) exit 1 ;; esac
    [ $(($(date +%s) - since)) -gt 1500 ] && { say "NO CHANGE for 25 minutes; the job may be waiting for a node or gone"; exit 1; }
    sleep "${S318_POLL:-20}"
done
mkdir -p "$S/out/logs"
for f in $(remote "cd $R/adni && ls stage318/result.json stage318/rule.txt stage318/logs/*.log logs/stage318.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=$S/out/logs/ ;; *) to=$S/out/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
cat "$S/out/rule.txt"
