#!/bin/bash
# Stage 254 inside one CPU-only Run:ai job (rules in causal/stage254/NOTES.md): the old box reader against the repaired
# one, and a box with its middle parcels, on stage 227's aligned bank and matched subjects (score254.py; existing bank
# and reports, no training). Nothing per subject leaves the cluster: only score.json, rules.txt and the log are
# meant to, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage254/job_s254.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage254
fail() { echo "$(date '+%F %T') stage 254 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage254:$D/stage235:$D/stage234:$D/stage223:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 254 on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage254"
[ -e "$O/score.json" ] && fail "adni/stage254/score.json already exists"
for f in "$A/stage235/score.json" "$A/stage234/score.json" "$A/stage212/parcels212.npz" "$A/bank_n4_96_coreg/bank_meta.json" \
         "$A/stage156/work/inputs.npz"; do
    [ -s "$f" ] || fail "missing $f"
done
python -c "import core254, score254, core235, region_adni as R, crop_gate, score179, score212, score213, score223, score234
assert score254.__file__.endswith('/stage254/score254.py'), score254.__file__
assert core254.__file__.endswith('/stage254/core254.py'), core254.__file__
assert core235.__file__.endswith('/stage235/core235.py'), core235.__file__
assert score223.__file__.endswith('/stage223/score223.py'), score223.__file__
assert score234.__file__.endswith('/stage234/score234.py'), score234.__file__
assert score212.__file__.endswith('/stage212/score212.py'), score212.__file__
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert len(score254.measure_keys()) == 37, len(score254.measure_keys())
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"

python "$D/stage254/score254.py" "$O/score.json" \
    --old-bank "$A/bank_n4_96" --new-bank "$A/bank_n4_96_coreg" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" \
    --cached235 "$A/stage235/score.json" --cached234 "$A/stage234/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score254.py exited with status $status and wrote no score.json"
python "$D/stage254/score254.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 254 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 254 DONE"
exit 0
