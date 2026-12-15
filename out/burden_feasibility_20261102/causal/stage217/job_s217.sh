#!/bin/bash
# Stage 217 inside one CPU-only Run:ai job (rules in causal/stage217/NOTES.md): stage 212's 256 boxes read from their 1 mm
# T1 voxels (bank_n4_192, on the 1 mm grid with stage 190's offsets) against their 2 mm voxels, then the rules.
# Nothing per subject is written. Only score.json and rules.txt are meant to leave the cluster, each checked for a
# subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage217/job_s217.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage217
fail() { echo "$(date '+%F %T') stage 217 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
export PYTHONPATH=$D/stage217:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 217 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage217/score.json already exists"
python -c "import region_adni as R, crop_gate, score179, score190, score212, score213, score217
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert crop_gate.__file__.endswith('/stage156/crop_gate.py'), crop_gate.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score212.__file__.endswith('/stage212/score212.py'), score212.__file__
assert score190.__file__.endswith('/stage190/score190.py'), score190.__file__
assert score217.__file__.endswith('/stage217/score217.py'), score217.__file__
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage190, stage212, stage213 and stage217 as expected; scikit-learn', sklearn.__version__, 'scipy',
      scipy.__version__, 'joblib', joblib.__version__)" || fail "modules"
python "$D/stage217/score217.py" "$O/score.json" --work "$A/stage156/work" --bank "$A/bank_n4_96" \
    --bank1 "$A/bank_n4_192" --parcels "$A/stage212/parcels212.npz" --cached212 "$D/stage217/stage212_score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score212.py exited with status $status and wrote no score.json"
python "$D/stage217/score217.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 217 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 217 DONE"
exit 0
