#!/bin/bash
# Stage 338: copies the group results back (each checked for subject IDs) and writes them out in old_runs.txt.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage338
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
mkdir -p $S/logs
for f in stage338/score.json logs/stage338.log stage338/logs/join.log; do
    k=$(ssh -o BatchMode=yes aicheadnode "test -f $A/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $A/$f || true; } || echo missing")
    [ "$k" = 0 ] || { echo "not copied ($k): $f"; exit 1; }
    to=$S/logs/; [ "$f" = stage338/score.json ] && to=$S/
    scp -q -o BatchMode=yes "aicheadnode:$A/$f" $to
done
grep -q "stage 338 scoring DONE" $S/logs/stage338.log || { echo "the job did not finish"; exit 1; }
source $S/env.sh
$PY $S/score338.py show $S/score.json --txt $S/old_runs.txt
