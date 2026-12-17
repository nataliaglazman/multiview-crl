#!/bin/bash
# Stage 235 inside one CPU-only Run:ai job (rules in causal/stage235/NOTES.md): stages 212, 213, 218, 223 and 227's
# own-part comparisons re-read with targets that do not share the readout's folds (score235.py; existing banks and
# exports, no training). Nothing per subject leaves the cluster: only score.json, rules.txt and the log are meant to,
# each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage235/job_s235.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage235
fail() { echo "$(date '+%F %T') stage 235 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage235:$D/stage223:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 235 on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage235"
[ -e "$O/score.json" ] && fail "adni/stage235/score.json already exists"
for f in "$A/stage212/score.json" "$A/stage213/score.json" "$A/stage218/score.json" "$A/stage223/score.json" \
         "$A/stage227/score.json" "$D/stage223/stage156_score.json" "$A/stage212/parcels212.npz" \
         "$D/stage156/crops_anat.npz" "$A/bank_n4_96_coreg/bank_meta.json" "$A/stage156/work/inputs.npz"; do
    [ -s "$f" ] || fail "missing $f"
done
for s in 42 1 2; do
    for f in "$A/stage213/exports/s${s}_trained.npz" "$A/stage218/exports/s${s}_160k.npz"; do
        [ -s "$f" ] || fail "missing $f"
    done
done
python -c "import core235, score235, region_adni as R, crop_gate, score179, score212, score213, score218, score223
assert score235.__file__.endswith('/stage235/score235.py'), score235.__file__
assert core235.__file__.endswith('/stage235/core235.py'), core235.__file__
assert score223.__file__.endswith('/stage223/score223.py'), score223.__file__
assert score218.__file__.endswith('/stage218/score218.py'), score218.__file__
assert score213.__file__.endswith('/stage213/score213.py'), score213.__file__
assert score212.__file__.endswith('/stage212/score212.py'), score212.__file__
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert R.BANK_KEYS == {'T1': 't1', 'FLAIR': 'flair'}, R.BANK_KEYS
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"

python "$D/stage235/score235.py" "$O/score.json" \
    --old-bank "$A/bank_n4_96" --new-bank "$A/bank_n4_96_coreg" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --crops "$D/stage156/crops_anat.npz" \
    --exports20k "$A/stage213/exports" --exports160k "$A/stage218/exports" \
    --cached156 "$D/stage223/stage156_score.json" --cached212 "$A/stage212/score.json" \
    --cached213 "$A/stage213/score.json" --cached218 "$A/stage218/score.json" \
    --cached223 "$A/stage223/score.json" --cached227 "$A/stage227/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --strict-margin 0.035 --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score235.py exited with status $status and wrote no score.json"
python "$D/stage235/score235.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 235 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 235 DONE"
exit 0
