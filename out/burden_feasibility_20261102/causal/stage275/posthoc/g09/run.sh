#!/bin/bash
# Stage 275 post hoc (21 Dec, after the readings): why does g09's block under-train without the residual?
# g09 alone (a parcels file with only g09), seed 166, 5,000 steps on the PC, records every 1,000; three arms:
#   nb31     no residual, batches of 31 code neighbours (stage 275's setting)
#   nb1999   no residual, 1,999 neighbours (near-random batches)
#   res31    with the residual, 31 neighbours (stage 171's setting)
# Read: the records' cross-view r and per-factor test reads. Loss values are not comparable across batch arms.
set -uo pipefail
cd "$(dirname "$0")/../../../../../.."
D=out/burden_feasibility_20261102
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
S=$D/causal/stage275
O=$S/posthoc/g09
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
$PY -c "
import numpy as np
z = np.load('$D/causal/stage151/parcels.npz'); g = z['geometric']
np.savez('$O/g09_only.npz', geometric=np.where(g == 9, 0, -1).astype(np.int16), domain=z['domain'])
"
for arm in nb31 nb1999 res31; do
    case $arm in
        nb31) extra="--no-residual --code-neighbours 31";;
        nb1999) extra="--no-residual --code-neighbours 1999";;
        res31) extra="--code-neighbours 31";;
    esac
    echo "$(date '+%F %T') $arm"
    rm -rf $O/$arm
    $PY $S/parcel_warm.py $D/bank_causal_nofield_fixedpos $O/$arm cold 5000 1000 --seed 166 --parcels $O/g09_only.npz \
        --key geometric --untied --parcel-batches $extra --device cuda > $O/$arm.log 2>&1 || { echo "$arm FAILED"; exit 1; }
done
echo "$(date '+%F %T') G09 DONE"
