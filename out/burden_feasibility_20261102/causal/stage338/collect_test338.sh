#!/bin/bash
# Stage 338: copies the group results back (each checked for subject IDs) and reads them by the rules into rules.txt.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage338
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
mkdir -p $S/logs
for f in stage338/test/score.json logs/stage338_test.log stage338/test/logs/join.log; do
    k=$(ssh -o BatchMode=yes aicheadnode "test -f $A/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $A/$f || true; } || echo missing")
    [ "$k" = 0 ] || { echo "not copied ($k): $f"; exit 1; }
    to=$S/logs/; mkdir -p $S/test; [ "$f" = stage338/test/score.json ] && to=$S/test/
    scp -q -o BatchMode=yes "aicheadnode:$A/$f" $to
done
grep -q "stage 338 test DONE" $S/logs/stage338_test.log || { echo "the job did not finish"; exit 1; }
source $S/env.sh
$PY $S/test338.py rules $S/test/score.json --txt $S/rules.txt
