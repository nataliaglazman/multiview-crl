#!/bin/bash
# Stage 215's scoring inside one CPU-only Run:ai job (rules in causal/stage215/NOTES.md), submitted by wait_s215.sh once
# the three continued seeds' exports exist: each seed's 40,000-step code against its own 20,000-step code (stage 213's)
# and the boxes' T1 components, then the rules. Nothing per subject is written. Only score.json and rules.txt are meant to leave the cluster, each
# checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage215/job_score215.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage215
fail() { echo "$(date '+%F %T') stage 215 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 215 scoring on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage215/score.json already exists"
for s in 42 1 2; do
    for f in "$O/exports/s${s}_40k.npz" "$A/stage213/exports/s${s}_trained.npz"; do
        [ -s "$f" ] || fail "missing $f"
    done
done
python -c "import region_adni as R, crop_gate, score179, score212, score213, score_codes
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert crop_gate.__file__.endswith('/stage156/crop_gate.py'), crop_gate.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score212.__file__.endswith('/stage212/score212.py'), score212.__file__
assert score213.__file__.endswith('/stage213/score213.py'), score213.__file__
assert score_codes.__file__.endswith('/stage214/score_codes.py'), score_codes.__file__
import sklearn; print('modules: stage156, stage179, stage212, stage213 and stage214 as expected; scikit-learn', sklearn.__version__)" \
    || fail "modules"
python "$D/stage214/score_codes.py" "$O/score.json" --stage 215 --set s42_40k=$O/exports/s42_40k.npz --set s42_20k=$A/stage213/exports/s42_trained.npz --set s42_40k_flair=$O/exports/s42_40k.npz:flair --set s1_40k=$O/exports/s1_40k.npz --set s1_20k=$A/stage213/exports/s1_trained.npz --set s1_40k_flair=$O/exports/s1_40k.npz:flair --set s2_40k=$O/exports/s2_40k.npz --set s2_20k=$A/stage213/exports/s2_trained.npz --set s2_40k_flair=$O/exports/s2_40k.npz:flair --runs s42=$O/runs/s42 --runs s1=$O/runs/s1 --runs s2=$O/runs/s2 \
    --work "$A/stage156/work" --bank "$A/bank_n4_96" --parcels "$A/stage212/parcels212.npz" \
    --cached212 "$D/stage215/stage212_score.json" --crops "$D/stage156/crops_anat.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score213.py exited with status $status and wrote no score.json"
python "$D/stage214/score_codes.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 215 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 215 DONE"
exit 0
