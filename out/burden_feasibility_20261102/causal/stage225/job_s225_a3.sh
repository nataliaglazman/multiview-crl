#!/bin/bash
# Stage 225 amendment A3 inside one CPU-only Run:ai job (rules in causal/stage225/NOTES.md): the 70% graph (730
# subjects, no biomarkers) and A1's 40% graph (303 subjects, plasma and tau PET), each with RCIT and with rank-transformed
# Fisher z; the same 32 boxes, tiers, null and rules. causal-learn installs offline from stage 115's wheels. Nothing per
# subject is written. Only the four score_*.json and rules_*.txt are meant to leave the cluster, each checked for a
# subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage225/job_s225_a3.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage225
fail() { echo "$(date '+%F %T') stage 225 A3 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
echo "$(date '+%F %T') stage 225 on $(hostname); $(nproc) CPUs visible"
for c in 70_rcit 70_rankz 40_rcit 40_rankz; do [ -e "$O/score_$c.json" ] && fail "adni/stage225/score_$c.json already exists"; done
rm -rf "$O/vendor_a3"
python -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor_a3" "$D/stage115"/wheels/*.whl \
    || fail "causal-learn could not be installed from stage115/wheels"
export PYTHONPATH=$O/vendor_a3:$D/stage225:$D/stage221:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import region_adni as R, score179, score221, score225_a3
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score221.__file__.endswith('/stage221/score221.py'), score221.__file__
assert score225_a3.__file__.endswith('/stage225/score225_a3.py'), score225_a3.__file__
import sys, adni_width, chart_check
for m in ('adni_width', 'chart_check', 'pool_check', 'holds', 'own_directions', 'compress_code', 'code_audit', 'warm', 'batch_price', 'bank'):
    assert sys.modules[m].__file__.endswith('/stage221/' + m + '.py'), sys.modules[m].__file__
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage221 (scorer and width code), stage225 and causal-learn as expected')" || fail "modules"
for c in 70_rcit 70_rankz 40_rcit 40_rankz; do
    cov=${c%_*}; test=${c#*_}
    if [ "$cov" = 70 ]; then extra="--coverage 0.70 --min-cases 500"; else extra="--coverage 0.40 --min-cases 300"; fi
    python "$D/stage225/score225_a3.py" "$O/score_$c.json" --codes "$A/stage218/exports" --work "$A/stage156/work" \
        --bank "$A/bank_n4_96" \
        --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
        --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
        --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
        --jobs 30 --test "$test" $extra
    status=$?
    [ -s "$O/score_$c.json" ] || fail "score225_a3.py ($c) exited with status $status and wrote no score_$c.json"
    python "$D/stage225/score225_a3.py" rules "$O/score_$c.json" --summary "$O/rules_$c.txt" > /dev/null || fail "rules ($c)"
    for f in "$O/score_$c.json" "$O/rules_$c.txt"; do
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
    done
    grep -q '"stopped"' "$O/score_$c.json" && echo "$(date '+%F %T') stage 225 A3 $c stops on a check (see rules_$c.txt)"
    echo "$(date '+%F %T') stage 225 A3 $c done"
done
echo "$(date '+%F %T') stage 225 A3 DONE"
exit 0
