#!/bin/bash
# Stage 225 amendment A2 inside one CPU-only Run:ai job (rules in causal/stage225/NOTES.md; 40% coverage, floor 300,
# panels dropped by the cases they cost): a tiered PC graph on the first shared
# direction of the 32 most seed-stable boxes (stage 218's 160,000-step codes, stage 221's shared part) with the clinical
# variables, against a permutation null, then the rules. causal-learn is installed offline from stage 115's wheels into
# adni/stage225/vendor_a2. Nothing per subject is written. Only score_same303.json and rules_same303.txt are meant to leave the cluster,
# each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage225/job_s225_a2.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage225
fail() { echo "$(date '+%F %T') stage 225 A2 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
echo "$(date '+%F %T') stage 225 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score_same303.json" ] && fail "adni/stage225/score_same303.json already exists"
rm -rf "$O/vendor_a2"
python -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor_a2" "$D/stage115"/wheels/*.whl \
    || fail "causal-learn could not be installed from stage115/wheels"
export PYTHONPATH=$O/vendor_a2:$D/stage225:$D/stage221:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import region_adni as R, score179, score221, score225_a2
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score221.__file__.endswith('/stage221/score221.py'), score221.__file__
assert score225_a2.__file__.endswith('/stage225/score225_a2.py'), score225_a2.__file__
import sys, adni_width, chart_check
for m in ('adni_width', 'chart_check', 'pool_check', 'holds', 'own_directions', 'compress_code', 'code_audit', 'warm', 'batch_price', 'bank'):
    assert sys.modules[m].__file__.endswith('/stage221/' + m + '.py'), sys.modules[m].__file__
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage221 (scorer and width code), stage225 and causal-learn as expected')" || fail "modules"
python "$D/stage225/score225_a2.py" "$O/score_same303.json" --codes "$A/stage218/exports" --work "$A/stage156/work" \
    --bank "$A/bank_n4_96" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30 --coverage 0.40 --min-cases 300 --no-biomarkers
status=$?
[ -s "$O/score_same303.json" ] || fail "score225_a2.py exited with status $status and wrote no score_same303.json"
python "$D/stage225/score225_a2.py" rules "$O/score_same303.json" --summary "$O/rules_same303.txt" > /dev/null || fail "rules"
for f in "$O/score_same303.json" "$O/rules_same303.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score_same303.json" && echo "$(date '+%F %T') stage 225 A2 stops on a check (see rules_same303.txt)"
echo "$(date '+%F %T') stage 225 A2 DONE"
exit 0
