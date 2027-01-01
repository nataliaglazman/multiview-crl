#!/bin/bash
# Stage 346: copies the group results back (each checked for subject IDs) and reads them by the rules into rules.txt.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage346
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
mkdir -p $S/logs
for f in stage346/score.json logs/stage346.log stage346/logs/join.log; do
    k=$(ssh -o BatchMode=yes aicheadnode "test -f $A/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $A/$f || true; } || echo missing")
    [ "$k" = 0 ] || { echo "not copied ($k): $f"; exit 1; }
    to=$S/logs/; [ "$f" = stage346/score.json ] && to=$S/
    scp -q -o BatchMode=yes "aicheadnode:$A/$f" $to
done
grep -q "stage 346 DONE" $S/logs/stage346.log || { echo "the job did not finish"; exit 1; }
source $S/env.sh
$PY $S/score346.py rules $S/score.json --txt $S/rules.txt
