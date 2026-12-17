#!/bin/bash
# Stage 237 inside one CPU-only Run:ai job (rules in causal/stage237/NOTES.md): stage 225 A1's 40% graph rebuilt and
# checked against A1's graphs and stage 232's correlation matrices (gate G1); stage 232's unmerged composite graph on its
# own 100 80% subsamples per seed (gate G2); then, with the two tau PET measures merged into one node, the composite
# graph (R237b) and the ten-score graph (R237a) on the same subsamples. causal-learn is installed offline from stage
# 115's wheels into adni/stage237/vendor. Nothing per subject is written. Only score.json and rules.txt are meant to
# leave the cluster, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage237/job_s237.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage237
fail() { echo "$(date '+%F %T') stage 237 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
echo "$(date '+%F %T') stage 237 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage237/score.json already exists"
for f in stage225/score_cov40.json stage232/score.json; do
    [ -s "$A/$f" ] || fail "adni/$f is missing"
done
rm -rf "$O/vendor"
python -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl \
    || fail "causal-learn could not be installed from stage115/wheels"
export PYTHONPATH=$O/vendor:$D/stage237:$D/stage232:$D/stage226:$D/stage225:$D/stage221:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import region_adni as R, score179, score221, score225, score225_a1, score226, score232, score237
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score221.__file__.endswith('/stage221/score221.py'), score221.__file__
assert score225.__file__.endswith('/stage225/score225.py'), score225.__file__
assert score225_a1.__file__.endswith('/stage225/score225_a1.py'), score225_a1.__file__
assert score226.__file__.endswith('/stage226/score226.py'), score226.__file__
assert score232.__file__.endswith('/stage232/score232.py'), score232.__file__
assert score237.__file__.endswith('/stage237/score237.py'), score237.__file__
import sys, adni_width, chart_check
for m in ('adni_width', 'chart_check', 'pool_check', 'holds', 'own_directions', 'compress_code', 'code_audit', 'warm', 'batch_price', 'bank'):
    assert sys.modules[m].__file__.endswith('/stage221/' + m + '.py'), sys.modules[m].__file__
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage221 (scorer and width code), stage225 (and A1), stage226, stage232, stage237 and causal-learn as expected')" \
    || fail "modules"
python "$D/stage237/score237.py" "$O/score.json" --codes "$A/stage218/exports" --work "$A/stage156/work" \
    --bank "$A/bank_n4_96" --stage225-a1 "$A/stage225/score_cov40.json" --stage232 "$A/stage232/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score237.py exited with status $status and wrote no score.json"
python "$D/stage237/score237.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 237 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 237 DONE"
exit 0
