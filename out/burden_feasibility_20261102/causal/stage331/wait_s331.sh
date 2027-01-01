#!/bin/bash
# Stage 331: watcher, started from memory by submit_s331.sh: waits for the job's last line, copies the group results back (each checked for subject IDs) and shows
# the report. Read-only on the cluster. It trusts the job's own log, not Run:ai's list, and stops with a message if nothing has changed for 25 minutes.
set -uo pipefail
S=${S331_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage331} # a test sets S331_HOME
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
old= since=$(date +%s)
while true; do
    now=$(remote "cd $R/adni; echo \"starts \$(grep -c 'graph test on' logs/stage331.log), parts \$(ls stage331/parts 2> /dev/null | grep -c npz) of 26; \$(tail -n 1 logs/stage331.log | cut -c1-200)\"" 2> /dev/null)
    if [ -n "$now" ] && [ "$now" != "$old" ]; then say "$now"; old=$now since=$(date +%s); fi
    case "$now" in *"GRAPH TEST DONE"*) break ;; *"GRAPH TEST FAILED"*) exit 1 ;; esac
    [ $(($(date +%s) - since)) -gt 1500 ] && { say "NO CHANGE for 25 minutes; the job may be waiting for a node or gone"; exit 1; }
    sleep "${S331_POLL:-20}"
done
mkdir -p "$S/out/logs"
for f in $(remote "cd $R/adni && ls stage331/result.json stage331/again.json stage331/rule.txt stage331/logs/*.log logs/stage331.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=$S/out/logs/ ;; *) to=$S/out/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
cat "$S/out/rule.txt"
