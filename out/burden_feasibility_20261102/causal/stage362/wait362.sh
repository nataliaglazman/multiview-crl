#!/bin/bash
# Stage 362: started by submit362.sh. Waits for the job's last line, then copies the group results back to out/ (each file is first checked for subject IDs). It only reads on the cluster.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
old= since=$(date +%s)
while true; do
    now=$(remote "tail -n 1 $R/adni/logs/stage362.log | cut -c1-300" 2> /dev/null)
    if [ -n "$now" ] && [ "$now" != "$old" ]; then say "$now"; old=$now since=$(date +%s); fi
    case "$now" in *"GRAPH CHECKS DONE"*) break ;; *"GRAPH CHECKS FAILED"*) break ;; esac
    [ $(($(date +%s) - since)) -gt 21600 ] && { say "NO CHANGE for 6 hours: the job may be waiting for a node, or gone"; exit 1; }
    sleep 20
done
mkdir -p out/logs
for f in $(remote "cd $R/adni && ls stage362/result.json stage362/rule.txt stage362/logs/*.log logs/stage362.log 2> /dev/null"); do
    if [ "$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")" = 0 ]; then
        case "$f" in *.log) to=out/logs/ ;; *) to=out/ ;; esac
        scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"
    else
        say "not copied, it may hold a subject ID: $f"
    fi
done
say "copied back"
