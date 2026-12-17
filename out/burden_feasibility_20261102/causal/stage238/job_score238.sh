#!/bin/bash
# Stage 238's scoring inside one CPU-only Run:ai job (rules in causal/stage238/NOTES.md): score238.py reads the
# code-batch box codes against stage 213's plain ones under stage 235's corrected readout (R238a) and the boxes'
# redundancy (R238b), after gates G1 to G3. Nothing per subject leaves the cluster: only score.json, rules.txt and the
# log are meant to, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage238/job_score238.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage238
fail() { echo "$(date '+%F %T') stage 238 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage238:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 238 scoring on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage238/score.json already exists"
for f in "$A/stage213/score.json" "$A/stage235/score.json" "$A/stage212/parcels212.npz" "$A/stage156/work/inputs.npz" \
         "$A/bank_n4_96/manifest.csv"; do
    [ -s "$f" ] || fail "missing $f"
done
for s in 42 1 2; do
    for f in "$O/exports/s${s}_trained.npz" "$O/exports/s${s}_untrained.npz" "$O/runs/s${s}/log.jsonl" \
             "$A/stage213/exports/s${s}_trained.npz" "$A/stage213/runs/s${s}/log.jsonl" "$A/stage218/exports/s${s}_160k.npz"; do
        [ -s "$f" ] || fail "missing $f"
    done
done
python -c "import score238, core235, score235, score225, score221, adni_width, chart_check, region_adni as R
import score179, score212, score218, score223
for m, where in ((score238, '/stage238/'), (core235, '/stage235/'), (score235, '/stage235/'), (score225, '/stage225/'),
                 (score221, '/stage221/'), (adni_width, '/stage221/'), (chart_check, '/stage221/'),
                 (R, '/stage156/'), (score223, '/stage223/'), (score218, '/stage218/'), (score212, '/stage212/')):
    assert where in m.__file__, (m.__name__, m.__file__)
assert R.BANK_KEYS == {'T1': 't1', 'FLAIR': 'flair'}, R.BANK_KEYS
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"

python "$D/stage238/score238.py" "$O/score.json" --bank "$A/bank_n4_96" --work "$A/stage156/work" \
    --parcels "$A/stage212/parcels212.npz" --plain "$A/stage213/exports" --cb "$O/exports" \
    --plain-runs "$A/stage213/runs" --cb-runs "$O/runs" --exports160k "$A/stage218/exports" \
    --cached213 "$A/stage213/score.json" --cached235 "$A/stage235/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score238.py exited with status $status and wrote no score.json"
python "$D/stage238/score238.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 238 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 238 DONE"
exit 0
