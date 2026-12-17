#!/bin/bash
# Stage 243 inside one CPU-only Run:ai job (rules in causal/stage243/NOTES.md): score243.py reads stage 212's 256 boxes
# at 2 mm (bank_n4_96) and at 1 mm (bank_n4_192), T1 and FLAIR apart, under stage 235's corrected readout (R243a FLAIR,
# R243b T1), after gates G1 to G4. Nothing per subject leaves the cluster: only score.json, rules.txt and the log are
# meant to, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage243/job_s243.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage243
fail() { echo "$(date '+%F %T') stage 243 FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 243 on $(hostname); $(nproc) CPUs visible"
export PYTHONPATH=$D/stage243:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -e "$O/score.json" ] && fail "adni/stage243/score.json already exists"
for f in "$A/stage235/score.json" "$A/stage212/parcels212.npz" "$A/stage156/work/inputs.npz" "$A/bank_n4_96/manifest.csv" \
         "$A/bank_n4_96/bank_meta.json" "$A/bank_n4_192/bank_meta.json"; do
    [ -s "$f" ] || fail "missing $f"
done
for b in bank_n4_96 bank_n4_192; do
    for split in train val test; do
        for k in t1 flair ids; do [ -s "$A/$b/${split}_$k.npy" ] || fail "missing $A/$b/${split}_$k.npy"; done
    done
done
mkdir -p "$O" || fail "cannot create $O"
python -c "import score243, core235, score235, score223, score213, score212, score190, score179, adni_bank, region_adni as R
for m, where in ((score243, '/stage243/'), (core235, '/stage235/'), (score235, '/stage235/'), (score223, '/stage223/'),
                 (score213, '/stage213/'), (score212, '/stage212/'), (score190, '/stage190/'), (score179, '/stage179/'),
                 (R, '/stage156/'), (adni_bank, '/burden_feasibility_20261102/adni_bank.py')):
    assert where in m.__file__, (m.__name__, m.__file__)
assert R.COMPONENTS == 64, R.COMPONENTS
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"

python "$D/stage243/score243.py" "$O/score.json" --bank "$A/bank_n4_96" --bank1 "$A/bank_n4_192" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --cached235 "$A/stage235/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score243.py exited with status $status and wrote no score.json"
if [ "$status" != 0 ] && ! grep -q '"stopped"' "$O/score.json"; then fail "score243.py exited with status $status"; fi
python "$D/stage243/score243.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 243 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 243 DONE"
exit 0
