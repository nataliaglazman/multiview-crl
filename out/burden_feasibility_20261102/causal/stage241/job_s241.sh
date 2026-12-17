#!/bin/bash
# Stage 241 inside one CPU-only Run:ai job (rules in causal/stage241/NOTES.md): the own parts of MTL and DGM under three
# definitions (A, N, G) and two reads (U, C), on stage 227's aligned bank and matched subjects (score241.py; existing
# banks and exports, no training). Nothing per subject leaves the cluster: only score.json, rules.txt and the log are
# meant to, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage241/job_s241.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage241
fail() { echo "$(date '+%F %T') stage 241 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage241:$D/stage235:$D/stage223:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 241 on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage241"
[ -e "$O/score.json" ] && fail "adni/stage241/score.json already exists"
for f in "$A/stage235/score.json" "$A/stage212/parcels212.npz" "$A/bank_n4_96_coreg/bank_meta.json" \
         "$A/stage156/work/inputs.npz"; do
    [ -s "$f" ] || fail "missing $f"
done
for s in 42 1 2; do
    [ -s "$A/stage218/exports/s${s}_160k.npz" ] || fail "missing $A/stage218/exports/s${s}_160k.npz"
done
python -c "import noise241, score241, core235, region_adni as R, crop_gate, score179, score212, score218, score223
assert score241.__file__.endswith('/stage241/score241.py'), score241.__file__
assert noise241.__file__.endswith('/stage241/noise241.py'), noise241.__file__
assert core235.__file__.endswith('/stage235/core235.py'), core235.__file__
assert score223.__file__.endswith('/stage223/score223.py'), score223.__file__
assert score218.__file__.endswith('/stage218/score218.py'), score218.__file__
assert score212.__file__.endswith('/stage212/score212.py'), score212.__file__
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert len(score241.measure_keys()) == 37, len(score241.measure_keys())
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"

python "$D/stage241/score241.py" "$O/score.json" \
    --old-bank "$A/bank_n4_96" --new-bank "$A/bank_n4_96_coreg" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" \
    --exports160k "$A/stage218/exports" --cached235 "$A/stage235/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score241.py exited with status $status and wrote no score.json"
python "$D/stage241/score241.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 241 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 241 DONE"
exit 0
