#!/bin/bash
# Stage 167 on the PC (rules in HANDOFF section 6, written 9 Dec about 10:40: "both arms for 200 steps on the PC's
# 3090, with speed and memory recorded"): arm A's smoke, stage 167's trainer without --parcel-batches, GEO16, seed 166,
# 200 steps, records every 100, --keep-step 100 (smoke.sh ran the parity check and arm B's smoke).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage167
O=$S/smoke
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
echo "$(date '+%F %T') arm A smoke"
rm -rf $O/a_s166
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $O/gpu_mem_a.txt &
MON=$!
$PY $S/parcel_warm.py $D/bank_causal_nofield_fixedpos $O/a_s166 cold 200 100 --seed 166 \
    --parcels $D/causal/stage151/parcels.npz --key geometric --keep-step 100 --device cuda > $O/a_s166.log 2>&1
rc=$?
kill $MON
echo "arm A smoke exit $rc, peak GPU memory $(sort -n $O/gpu_mem_a.txt | tail -1) MiB, $(grep -o '[0-9.]*s/step' $O/a_s166.log | tail -1)"
[ $rc -eq 0 ] && test -f $O/a_s166/model_100.pt || exit 1
echo "$(date '+%F %T') SMOKE A DONE"
