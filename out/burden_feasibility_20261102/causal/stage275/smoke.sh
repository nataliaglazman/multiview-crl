#!/bin/bash
# Stage 275 smoke on the PC: stage 171's untied arm (--untied --parcel-batches, GEO16, seed 166) with --no-residual,
# 200 steps, records every 100, --keep-step 100; exit code, speed, peak GPU memory, then the trained and untrained
# exports. No reading; nothing is submitted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
BANK=$D/bank_causal_nofield_fixedpos
GEO=$D/causal/stage151/parcels.npz
S=$D/causal/stage275
O=$S/smoke
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p $O
echo "$(date '+%F %T') smoke untied, parcel batches, no residual"
rm -rf $O/nores_s166
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $O/gpu.txt &
MON=$!
$PY $S/parcel_warm.py $BANK $O/nores_s166 cold 200 100 --seed 166 --parcels $GEO --key geometric --untied \
    --parcel-batches --no-residual --keep-step 100 --device cuda > $O/nores_s166.log 2>&1
rc=$?
kill $MON
echo "stage 275 smoke exit $rc, peak GPU memory $(sort -n $O/gpu.txt | tail -1) MiB," \
     "$(grep -o '[0-9.]*s/step' $O/nores_s166.log | tail -1)" | tee -a $O/summary.txt
[ $rc -eq 0 ] || exit 1
for args in "" "--untrained"; do
    tag=$(echo "$args" | tr -d ' -')
    $PY $S/parcel_warm.py export $O/nores_s166 $O/nores_s166_${tag:-trained}.npz $args --device cuda 2>&1 \
        | tail -1 | tee -a $O/summary.txt || exit 1
done
echo "$(date '+%F %T') SMOKE DONE" | tee -a $O/summary.txt
