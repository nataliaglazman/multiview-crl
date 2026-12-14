#!/bin/bash
# Stage 191 inside one CPU-only Run:ai job (rules in causal/stage191/NOTES.md): score191.py on stage 156's subjects,
# the per-subject SynthSeg segmentations stage 165 used and the 2 mm bank (Dice check only), then the rules. Only
# score.json and rules.txt (aggregates over subjects) are meant to leave the cluster; each is checked for a subject ID.
#   bash out/burden_feasibility_20261102/stage191/job_s191.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage191
SEGS=/nfs/home/nglazman/data/ADNI_synthseg_segs_mni
mkdir -p "$O"
export PYTHONPATH=$D/stage191:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 191 on $(hostname)"
python -c "import region_adni as R, crop_gate, score179, score191, adni_bank, nibabel
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py') and score191.__file__.endswith('/stage191/score191.py')
print('modules: stage156 for region_adni and crop_gate; stage179 for score179; stage191 for score191; adni_bank', adni_bank.__file__)"
python "$D/stage191/score191.py" "$O/score.json" --work "$A/stage156/work" --bank "$A/bank_n4_96" --segs "$SEGS" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 16
python "$D/stage191/score191.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 191 DONE"
