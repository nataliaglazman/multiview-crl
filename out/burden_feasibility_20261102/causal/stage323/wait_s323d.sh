#!/bin/bash
# Stage 323, part 4: watcher, started from memory by submit_s323d.sh: waits for the job's last line, copies the group results back (each checked for
# subject IDs) and shows the rules. Read-only on the cluster. It trusts the job's own log, not Run:ai's list, which misreports states, and
# stops with a message if nothing on the cluster has changed for 25 minutes.
set -uo pipefail
S=${S323_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage323}  # a test sets S323_HOME
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
old= since=$(date +%s)
while true; do
    now=$(remote "cd $R/adni; echo \"starts \$(grep -c 'other-studies test on' logs/stage323d.log), parts \$(ls stage323d/parts 2> /dev/null | grep -c npz) of 150; \$(tail -n 1 logs/stage323d.log | cut -c1-200)\"" 2> /dev/null)
    if [ -n "$now" ] && [ "$now" != "$old" ]; then say "$now"; old=$now since=$(date +%s); fi
    case "$now" in *"OTHER-STUDIES TEST DONE"*) break ;; *"OTHER-STUDIES TEST FAILED"*) exit 1 ;; esac
    [ $(($(date +%s) - since)) -gt 1500 ] && { say "NO CHANGE for 25 minutes; the job may be waiting for a node or gone"; exit 1; }
    sleep "${S323_POLL:-20}"
done
mkdir -p "$S/out_studies/logs"
for f in $(remote "cd $R/adni && ls stage323d/result.json stage323d/rule.txt stage323d/logs/join.log logs/stage323d.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=$S/out_studies/logs/ ;; *) to=$S/out_studies/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
cat "$S/out_studies/rule.txt"
