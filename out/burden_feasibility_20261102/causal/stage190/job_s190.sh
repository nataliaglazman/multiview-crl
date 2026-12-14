#!/bin/bash
# Stage 190 inside one CPU-only Run:ai job (rules in causal/stage190/NOTES.md, with amendment A1: the 1 mm regions on
# the bank builder's grid): score190.py on the 1 mm and 2 mm banks
# with stage 156's inputs as stage 179's scoring job passed them, then the rules. Only score.json and rules.txt
# (aggregates over subjects) are meant to leave the cluster; each is checked for a subject ID first.
#   bash out/burden_feasibility_20261102/stage190/job_s190.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage190
mkdir -p "$O"
export PYTHONPATH=$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 190 on $(hostname)"
python -c "import region_adni as R, crop_gate, score179, score190, adni_bank
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py') and score190.__file__.endswith('/stage190/score190.py')
assert adni_bank.__file__.endswith('/burden_feasibility_20261102/adni_bank.py'), adni_bank.__file__
print('modules: stage156 for region_adni and crop_gate; stage179 for score179; stage190 for score190; adni_bank')"
python "$D/stage190/score190.py" "$O/score.json" --work "$A/stage156/work" --bank2 "$A/bank_n4_96" \
    --bank1 "$A/bank_n4_192" --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 16
python "$D/stage190/score190.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 190 DONE"
