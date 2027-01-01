#!/bin/bash
# Stage 342: watcher, started from memory by submit_s342.sh: waits for the job's last line, copies the group results back (each checked for subject IDs) and shows
# the rules. Read-only on the cluster. It trusts the job's own log, not Run:ai's list, and stops with a message if nothing has changed for 25 minutes.
set -uo pipefail
S=${S342_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage342} # a test sets S342_HOME
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
old= since=$(date +%s)
while true; do
    now=$(remote "cd $R/adni; echo \"starts \$(grep -c 'region test on' logs/stage342.log); \$(tail -n 1 logs/stage342.log | cut -c1-200)\"" 2> /dev/null)
    if [ -n "$now" ] && [ "$now" != "$old" ]; then say "$now"; old=$now since=$(date +%s); fi
    case "$now" in *"REGION TEST DONE"*) break ;; *"REGION TEST FAILED"*) exit 1 ;; esac
    [ $(($(date +%s) - since)) -gt 1500 ] && { say "NO CHANGE for 25 minutes; the job may be waiting for a node or gone"; exit 1; }
    sleep "${S342_POLL:-20}"
done
mkdir -p "$S/out/logs"
for f in $(remote "cd $R/adni && ls stage342/result.json stage342/rule.txt stage342/run.log logs/stage342.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=$S/out/logs/ ;; *) to=$S/out/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
cat "$S/out/rule.txt"
