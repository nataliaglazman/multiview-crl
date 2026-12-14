#!/bin/bash
# Stage 179's scoring inside one CPU-only Run:ai job (rules in causal/stage179/NOTES.md): score179.py on the three
# seeds' exports with stage 156's inputs as job_s156.sh passed them, then the rules. Only score.json and rules.txt
# (aggregates over subjects) are meant to leave the cluster; each is checked for a subject ID first.
#   bash out/burden_feasibility_20261102/stage179/job_score.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage179
export PYTHONPATH=$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 179 scoring on $(hostname)"
python -c "import region_adni as R, crop_gate, read_map, block_map, score179
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert read_map.__file__.endswith('/stage156/read_map.py'), read_map.__file__
assert score179.__file__.endswith('/stage179/score179.py') and block_map.__file__.endswith('/stage179/block_map.py')
print('modules: stage156 for region_adni, crop_gate and read_map; stage179 for score179 and block_map')"
python "$D/stage179/score179.py" "$O/score.json" --work "$A/stage156/work" --exports "$O/exports" --bank "$A/bank_n4_96" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 16
python "$D/stage179/score179.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 179 scoring DONE"
