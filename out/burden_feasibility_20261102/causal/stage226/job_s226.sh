#!/bin/bash
# Stage 226 inside one CPU-only Run:ai job (rules in causal/stage226/NOTES.md): stage 225's graph rebuilt and checked
# equal to stage 225's (gate G1), then planted tier-2 outcomes with a known cause (a graph box, a box left out, age,
# nothing) at six strengths, and a bootstrap of the real graph. causal-learn is installed offline from stage 115's
# wheels into adni/stage226/vendor. Nothing per subject is written. Only score.json and rules.txt are meant to leave
# the cluster, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage226/job_s226.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage226
fail() { echo "$(date '+%F %T') stage 226 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
echo "$(date '+%F %T') stage 226 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage226/score.json already exists"
[ -s "$A/stage225/score.json" ] || fail "stage 225's score.json is missing"
rm -rf "$O/vendor"
python -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl \
    || fail "causal-learn could not be installed from stage115/wheels"
export PYTHONPATH=$O/vendor:$D/stage226:$D/stage225:$D/stage221:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import region_adni as R, score179, score221, score225, score226
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score221.__file__.endswith('/stage221/score221.py'), score221.__file__
assert score225.__file__.endswith('/stage225/score225.py'), score225.__file__
assert score226.__file__.endswith('/stage226/score226.py'), score226.__file__
import sys, adni_width, chart_check
for m in ('adni_width', 'chart_check', 'pool_check', 'holds', 'own_directions', 'compress_code', 'code_audit', 'warm', 'batch_price', 'bank'):
    assert sys.modules[m].__file__.endswith('/stage221/' + m + '.py'), sys.modules[m].__file__
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage221 (scorer and width code), stage225, stage226 and causal-learn as expected')" \
    || fail "modules"
python "$D/stage226/score226.py" "$O/score.json" --codes "$A/stage218/exports" --work "$A/stage156/work" \
    --bank "$A/bank_n4_96" --stage225 "$A/stage225/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score226.py exited with status $status and wrote no score.json"
python "$D/stage226/score226.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 226 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 226 DONE"
exit 0
