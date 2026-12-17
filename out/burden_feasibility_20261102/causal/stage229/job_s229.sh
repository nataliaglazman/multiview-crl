#!/bin/bash
# Stage 229 inside one CPU-only Run:ai job (rules in causal/stage229/NOTES.md): (A) stage 225's 70% graph rebuilt and
# checked (gates G1, G2), then with box 214 added: 80% subsamples and planted outcomes; (B) stage 225 A1's 40% graph
# rebuilt and checked (gate G3), then its biomarker edges and arrows on 80% subsamples, separating sets and planted
# biomarker outcomes. causal-learn is installed offline from stage 115's wheels into adni/stage229/vendor. Nothing
# per subject is written. Only score.json and rules.txt are meant to leave
# the cluster, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage229/job_s229.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage229
fail() { echo "$(date '+%F %T') stage 229 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
echo "$(date '+%F %T') stage 229 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage229/score.json already exists"
for f in stage225/score.json stage225/score_cov40.json stage226/score.json; do
    [ -s "$A/$f" ] || fail "adni/$f is missing"
done
rm -rf "$O/vendor"
python -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl \
    || fail "causal-learn could not be installed from stage115/wheels"
export PYTHONPATH=$O/vendor:$D/stage229:$D/stage226:$D/stage225:$D/stage221:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import region_adni as R, score179, score221, score225, score225_a1, score226, score229
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score221.__file__.endswith('/stage221/score221.py'), score221.__file__
assert score225.__file__.endswith('/stage225/score225.py'), score225.__file__
assert score225_a1.__file__.endswith('/stage225/score225_a1.py'), score225_a1.__file__
assert score226.__file__.endswith('/stage226/score226.py'), score226.__file__
assert score229.__file__.endswith('/stage229/score229.py'), score229.__file__
import sys, adni_width, chart_check
for m in ('adni_width', 'chart_check', 'pool_check', 'holds', 'own_directions', 'compress_code', 'code_audit', 'warm', 'batch_price', 'bank'):
    assert sys.modules[m].__file__.endswith('/stage221/' + m + '.py'), sys.modules[m].__file__
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage221 (scorer and width code), stage225 (and A1), stage226, stage229 and causal-learn as expected')" \
    || fail "modules"
python "$D/stage229/score229.py" "$O/score.json" --codes "$A/stage218/exports" --work "$A/stage156/work" \
    --bank "$A/bank_n4_96" --stage225 "$A/stage225/score.json" --stage225-a1 "$A/stage225/score_cov40.json" \
    --stage226 "$A/stage226/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score229.py exited with status $status and wrote no score.json"
python "$D/stage229/score229.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 229 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 229 DONE"
exit 0
