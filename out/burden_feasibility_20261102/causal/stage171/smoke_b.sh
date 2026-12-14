#!/bin/bash
# Stage 171, a second smoke (10 Dec, after stage 172's amendment made B80 the reference arm, so stage 171 would take
# arm B's batches): --untied with --parcel-batches, never run together before. GEO16, seed 166, 200 steps, records
# every 100, --keep-step 100, on the PC: exit code, speed and peak GPU memory. EXPORTS=1 also writes its four exports
# (the export path is the one the first smoke checked with --untied). No reading; nothing is submitted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
BANK=$D/bank_causal_nofield_fixedpos
GEO=$D/causal/stage151/parcels.npz
S=$D/causal/stage171
O=$S/smoke
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p $O
echo "$(date '+%F %T') smoke untied with parcel batches"
rm -rf $O/untied_b_s166
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $O/untied_b_gpu.txt &
MON=$!
$PY $S/parcel_warm.py $BANK $O/untied_b_s166 cold 200 100 --seed 166 --parcels $GEO --key geometric --untied \
    --parcel-batches --keep-step 100 --device cuda > $O/untied_b_s166.log 2>&1
rc=$?
kill $MON
echo "stage 171 untied_b_s166 (--untied --parcel-batches) exit $rc, peak GPU memory" \
     "$(sort -n $O/untied_b_gpu.txt | tail -1) MiB, $(grep -o '[0-9.]*s/step' $O/untied_b_s166.log | tail -1)" \
    | tee -a $O/smoke_b_summary.txt
[ $rc -eq 0 ] || exit 1
if [ "${EXPORTS:-0}" = 1 ]; then
    for args in "" "--checkpoint model_100.pt" "--untrained" "--shift-tag 2"; do
        tag=$(echo "$args" | tr -d ' -' | sed 's/checkpointmodel_\([0-9]*\).pt/at\1/')
        $PY $S/parcel_warm.py export $O/untied_b_s166 $O/untied_b_s166_${tag:-trained}.npz $args --device cuda 2>&1 \
            | tail -1 | tee -a $O/smoke_b_summary.txt || exit 1
    done
fi
echo "$(date '+%F %T') SMOKE B DONE" | tee -a $O/smoke_b_summary.txt
