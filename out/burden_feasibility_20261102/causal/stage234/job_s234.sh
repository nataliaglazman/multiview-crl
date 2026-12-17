#!/bin/bash
# Stage 234 inside one CPU-only Run:ai job (rules in causal/stage234/NOTES.md): stage 212's boxes merged on coordinates
# into nested parcels (64, 16, 4, whole brain); each box read alone (B, the gate; W) and with the whole brain (X) or
# its pyramid (P), on the aligned bank, T1 and FLAIR (score234.py). Nothing per subject leaves the cluster: only score.json, rules.txt
# and the log are meant to, each checked for a subject ID first. The job always exits 0; its last line says DONE or
# FAILED.
#   bash out/burden_feasibility_20261102/stage234/job_s234.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage234
fail() { echo "$(date '+%F %T') stage 234 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage234:$D/stage223:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 234 on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage234"
[ -e "$O/score.json" ] && fail "adni/stage234/score.json already exists"
for f in "$A/stage227/score.json" "$A/stage212/parcels212.npz" "$A/bank_n4_96_coreg/bank_meta.json"; do
    [ -s "$f" ] || fail "missing $f"
done
python -c "import region_adni as R, crop_gate, score179, score212, score213, score223, score234
assert score234.__file__.endswith('/stage234/score234.py'), score234.__file__
assert score223.__file__.endswith('/stage223/score223.py'), score223.__file__
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert score234.MARGIN is not None, 'no margin'
import sklearn; print('modules as expected; margin', score234.MARGIN, '; scikit-learn', sklearn.__version__)" \
    || fail "modules"
python "$D/stage234/score234.py" "$O/score.json" \
    --old-bank "$A/bank_n4_96" --new-bank "$A/bank_n4_96_coreg" --cached227 "$A/stage227/score.json" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score234.py exited with status $status and wrote no score.json"
python "$D/stage234/score234.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 234 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 234 DONE"
exit 0
