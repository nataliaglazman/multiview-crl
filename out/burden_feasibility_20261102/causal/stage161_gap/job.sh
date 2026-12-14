#!/bin/bash
# From the Run:ai checkout root, with this directory installed as stage161_gap.
set -euo pipefail
D=out/burden_feasibility_20261102
A=$D/adni
S=$D/stage161
O=$A/stage161_gap
mkdir -p "$O"
exec 9>"$O/job.lock"
flock -n 9
exec >> "$O/job.log" 2>&1
export PYTHONPATH=$S:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$D/stage161_gap/ventricle_gap.py" "$O/gap.json" "$A/stage156/work" "$A/bank_n4_96" \
    "$S/crops_anat.npz" "$A/stage161/pairs.json" --manifest "$A/bank_n4_96/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv"
echo "$(date -Is) stage 161 gap DONE"
