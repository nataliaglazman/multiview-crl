#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage144
export PYTHONPATH=$D/stage144:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16

echo "$(date '+%F %T') Stage 144 C3 own-part and whole-measure scoring on $(hostname)"
python "$D/stage144/high_res_whole.py" c3 "$O/c3_whole.json" --exports "$A/stage131/exports" \
    --ae64 "$A/stage120/trained.npz" --ae96 "$O/ae96/trained.npz" --bank3 "$A/bank_n4_64" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/c3_whole.json"; then
    echo "$O/c3_whole.json holds a subject ID"
    exit 1
fi
echo "$(date '+%F %T') Stage 144 C3 WHOLE DONE"
