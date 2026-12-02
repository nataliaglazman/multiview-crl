#!/bin/bash
# Stage 106: wait for burden-s106's log to end in DONE (at most 6 hours), then copy back only audit.json and summary.txt
# (aggregates) into causal/stage106/, after checking on the cluster that neither holds anything shaped like a subject
# ID. A failed job prints its log's last lines with any such ID masked.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
LOG=$R/adni/logs/stage106.log
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
mask() { sed -E 's/[0-9]{3}_S_[0-9]{3,5}/<id>/g; s/[^ ]*@[^ ]*/<user>/g'; }
deadline=$(( $(date +%s) + 6 * 3600 ))
while :; do
    last=$(remote "tail -1 $LOG 2>/dev/null" || true)
    case "$last" in *"stage 106 DONE"*) break ;; esac
    state=$(remote "runai training standard list --project nglazman 2>/dev/null | grep -w burden-s106" || true)
    if grep -qE 'Failed|Succeeded|Completed|Error' <<< "$state"; then
        echo "$(date '+%d %H:%M') burden-s106 ended without DONE:"
        remote "tail -15 $LOG 2>/dev/null" | mask
        exit 1
    fi
    if [ "$(date +%s)" -gt "$deadline" ]; then echo "$(date '+%d %H:%M') not done after 6 hours"; exit 1; fi
    sleep 120
done
for f in audit.json summary.txt; do
    if remote "grep -qE '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage106/$f"; then
        echo "$f holds something shaped like a subject ID; not copied"
        exit 1
    fi
done
scp -q -o BatchMode=yes "$HOST:$R/adni/stage106/audit.json" "$HOST:$R/adni/stage106/summary.txt" "$D/causal/stage106/"
echo "$(date '+%d %H:%M') copied audit.json and summary.txt"
head -12 "$D/causal/stage106/summary.txt"
