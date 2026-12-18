#!/bin/bash
# Stage 263 inside one CPU-only Run:ai job (rules in causal/stage263/NOTES.md): stage 237's data rebuilt and checked
# (gate G1: A1's boxes and graphs, stage 232's correlation matrices; G2: stage 237's graphs b0 and b give its stored
# per-subsample outcomes); stage 251's six exports (E512 and its untrained twin U512, seeds 42, 1, 2) checked and cut to
# 20 components (G3); PC through the test factory checked against causal-learn's own (G4); then the image as one block
# node in stage 237's graph b on the 303 subjects and stage 232's 100 80% subsamples per seed, per arm (T1, ruled by
# R263; described: cognition as a sink, FLAIR), with each block's partial and acquisition R2. causal-learn is installed
# offline from stage 115's wheels into adni/stage263/vendor. Nothing per subject is written. Only score.json and
# rules.txt are meant to leave the cluster, each checked for a subject ID first. The job always exits 0; its last line
# says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage263/job_s263.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage263
RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc
fail() { echo "$(date '+%F %T') stage 263 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
echo "$(date '+%F %T') stage 263 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage263/score.json already exists"
for f in stage225/score_cov40.json stage232/score.json stage237/score.json; do
    [ -s "$A/$f" ] || fail "adni/$f is missing"
done
for s in 42 1 2; do
    [ -s "$A/stage251/exports/${RUN}_s$s.npz" ] || fail "E512's s$s export is missing"
    [ -s "$A/stage251/exports_untrained/${RUN}_s${s}_untrained.npz" ] || fail "U512's s$s export is missing"
done
rm -rf "$O/vendor"
python -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl \
    || fail "causal-learn could not be installed from stage115/wheels"
# stage222 last: its warm.py must not shadow stage221's
export PYTHONPATH=$O/vendor:$D/stage263:$D/stage237:$D/stage232:$D/stage226:$D/stage225:$D/stage221:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import region_adni as R, score179, score221, score225, score225_a1, score226, score232, score237, score263
import seed_stability, crop_gate
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert crop_gate.__file__.endswith('/stage156/crop_gate.py'), crop_gate.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score221.__file__.endswith('/stage221/score221.py'), score221.__file__
assert score225.__file__.endswith('/stage225/score225.py'), score225.__file__
assert score225_a1.__file__.endswith('/stage225/score225_a1.py'), score225_a1.__file__
assert score226.__file__.endswith('/stage226/score226.py'), score226.__file__
assert score232.__file__.endswith('/stage232/score232.py'), score232.__file__
assert score237.__file__.endswith('/stage237/score237.py'), score237.__file__
assert score263.__file__.endswith('/stage263/score263.py'), score263.__file__
assert seed_stability.__file__.endswith('/stage222/seed_stability.py'), seed_stability.__file__
import sys, adni_width, chart_check
for m in ('adni_width', 'chart_check', 'pool_check', 'holds', 'own_directions', 'compress_code', 'code_audit', 'warm', 'batch_price', 'bank'):
    assert sys.modules[m].__file__.endswith('/stage221/' + m + '.py'), sys.modules[m].__file__
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import FisherZ
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
import causallearn.search.ConstraintBased.PC as P
assert hasattr(P, 'CIT'), 'PC has no test factory to plug into'
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage221 (scorer and width code), stage222 (seed_stability), stage225 (and A1), stage226, stage232, stage237, stage263 and causal-learn as expected')" \
    || fail "modules"
python "$D/stage263/score263.py" "$O/score.json" --codes "$A/stage218/exports" --work "$A/stage156/work" \
    --bank "$A/bank_n4_96" --stage225-a1 "$A/stage225/score_cov40.json" --stage232 "$A/stage232/score.json" \
    --stage237 "$A/stage237/score.json" --e512 "$A/stage251/exports/${RUN}_s{}.npz" \
    --u512 "$A/stage251/exports_untrained/${RUN}_s{}_untrained.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 16
status=$?
[ -s "$O/score.json" ] || fail "score263.py exited with status $status and wrote no score.json"
python "$D/stage263/score263.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 263 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 263 DONE"
exit 0
