#!/bin/bash
# Stage 257's diagnostic of gate G2 on V6's box 214 (diag257.py; the user, 18 Dec: "Run the diagnostic"), inside a Run:ai
# job. score257.py's nets part (stage257/a4/, the amended code) runs up to its gate; diag257.py takes the gate's place and
# stops there. It reads the components the 18 Dec network job saved and writes only adni/stage257/diag/diag.json (refused
# if it exists). Only diag.json and the log are meant to leave, each checked for a subject ID first. The job always exits
# 0, so Run:ai never reruns it; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage257/diag/job_diag257.sh
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
A=$D/adni
C=$D/stage257/a4
G=$D/stage257/diag
O=$A/stage257/diag
fail() { echo "$(date '+%F %T') stage 257 diag FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 257 diag on $(hostname); $(nproc) CPUs visible"
P=$G:$C:
for s in 254 252 247 245 243 241 235 234 225 223 221 218 214 213 212 190 179 156 90; do P=$P$D/stage$s:; done
export PYTHONPATH=$P$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O" || fail "cannot make adni/stage257/diag"
[ -e "$O/diag.json" ] && fail "adni/stage257/diag/diag.json already exists"
python -c "import diag257, core257, score257, core254, score252, score235, core235, score234, score223, score212, \
    score179, region_adni as R, crop_gate
for m, k in ((diag257, '257/diag'), (core257, '257/a4'), (score257, '257/a4'), (core254, 254), (score252, 252),
             (score235, 235), (core235, 235), (score234, 234), (score223, 223), (score212, 212), (score179, 179),
             (R, 156), (crop_gate, 156)):
    assert f'/stage{k}/' in m.__file__, (m.__name__, m.__file__)
assert 'amendment' in core257.held_to_old.__doc__ and hasattr(score257.Job, 'gate'), 'not the amended code'
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"
grep -q '"done": true' "$A/stage257/components/components257.json" 2> /dev/null || fail "the network job's components are not there"
[ -s "$A/stage252/score.json" ] || fail "missing adni/stage252/score.json"
python "$G/diag257.py" nets "$O/diag.json" --bank "$A/bank_n4_96" --components "$A/stage257/components" \
    --cached252 "$A/stage252/score.json" --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" --ae96-untrained "$A/stage144/ae96/untrained.npz" \
    --floors "$A/stage156/floors" --stage150 "$A/stage150" --manifest "$A/bank_n4_96/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --jobs 30
status=$?
[ -s "$O/diag.json" ] || fail "diag257.py exited with status $status and wrote no diagnostic"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/diag.json"; then fail "diag.json holds a subject ID"; fi
echo "$(date '+%F %T') stage 257 diag DONE"
exit 0
