#!/bin/bash
# Stage 221 inside one CPU-only Run:ai job (rules in causal/stage221/NOTES.md, amendment A1): each box's shared part,
# label-free width and block from the per-box T1-FLAIR codes (stage 218's 160,000-step exports, or stage 216's
# 80,000-step ones if stage 218 reads "lowers it"), the blocks' agreement across seeds, and their names, then the rules.
# The width code is the PC's own copy in stage221/ (adni_width, chart_check and the local modules they import).
# The blocks (per subject) are written to adni/stage221/ and stay on the cluster. Only score.json and rules.txt are
# meant to leave it, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage221/job_s221.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage221
fail() { echo "$(date '+%F %T') stage 221 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
export PYTHONPATH=$D/stage221:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 221 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage221/score.json already exists"
python -c "import region_adni as R, crop_gate, score179, score221
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert crop_gate.__file__.endswith('/stage156/crop_gate.py'), crop_gate.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score221.__file__.endswith('/stage221/score221.py'), score221.__file__
import sys, adni_width, chart_check, torch
for m in ('adni_width', 'chart_check', 'pool_check', 'holds', 'own_directions', 'compress_code', 'code_audit', 'warm', 'batch_price', 'bank'):
    assert sys.modules[m].__file__.endswith('/stage221/' + m + '.py'), sys.modules[m].__file__
import joblib, scipy, sklearn
print('modules: stage156, stage179, stage221 and the width code in stage221 as expected; scikit-learn', sklearn.__version__, 'scipy',
      scipy.__version__, 'joblib', joblib.__version__)" || fail "modules"
python "$D/stage221/score221.py" "$O/score.json" --stage218 "$A/stage218/score.json" \
    --long "$A/stage218/exports" --fallback "$A/stage216/exports" --work "$A/stage156/work" --bank "$A/bank_n4_96" \
    --features-out "$O" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score221.py exited with status $status and wrote no score.json"
python "$D/stage221/score221.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 221 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 221 DONE"
exit 0
