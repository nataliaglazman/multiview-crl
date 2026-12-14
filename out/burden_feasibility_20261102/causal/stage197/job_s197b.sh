#!/bin/bash
# Stage 197 inside one CPU-only Run:ai job (rules in causal/stage197/NOTES.md): NiftyReg stretch maps of the 2 mm T1
# bank (the template from 200 training subjects, then every subject), then score197.py on stage 156's anatomical crops
# and its rules. Only score.json and rules.txt (aggregates over subjects) are meant to leave the cluster; each is checked
# for a subject ID first. The per-subject maps stay in adni/stage197/.
#   bash out/burden_feasibility_20261102/stage197/job_s197b.sh   (amendment A3: CPU-only NiftyReg in binb, outputs in adni/stage197b)
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage197b
W=32
mkdir -p "$O"
export PATH=$PWD/$D/stage197/binb:$PATH
export PYTHONPATH=$D/stage197:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 197 on $(hostname); $(nproc) CPUs visible, $W workers"
cd "$D/stage197/binb"
sha256sum -c <<'EOF'
2e49f869acf0ddd09f02677032ee39287aa866331534f05737c5ddbdcc00e035  reg_aladin
c61c5131b10ee52483c177efb4aa52960da9997dc5083984aa3997adfd5db80e  reg_f3d
998a27d2760ad5bd0047e23c058ff10c9226c648ef417f8dc2afe2c3ce9481b7  reg_jacobian
EOF
cd - > /dev/null
reg_aladin --version > /dev/null && reg_f3d --version > /dev/null && reg_jacobian --version > /dev/null \
    || { echo "the NiftyReg binaries do not run here"; exit 1; }
echo "NiftyReg $(reg_f3d --version 2>&1 | tail -1) runs"
python -c "import region_adni as R, crop_gate, score179, score197, stretch197
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py') and score197.__file__.endswith('/stage197/score197.py')
assert stretch197.__file__.endswith('/stage197/stretch197.py'), stretch197.__file__
print('modules: stage156 for region_adni and crop_gate; stage179 for score179; stage197 for score197, stretch197')"
if [ ! -f "$O/template/template.json" ]; then
    python "$D/stage197/stretch197.py" template "$A/bank_n4_96" "$O/template" --workers $W
fi
if [ ! -f "$O/maps/stretch197.json" ]; then
    python "$D/stage197/stretch197.py" register "$A/bank_n4_96" "$O/template" "$O/maps" --workers $W
fi
python "$D/stage197/score197.py" "$O/score.json" --work "$A/stage156/work" --bank "$A/bank_n4_96" --maps "$O/maps" \
    --crops "$D/stage156/crops_anat.npz" --cached156 "$D/stage197/stage156_score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 16
python "$D/stage197/score197.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 197 DONE"
