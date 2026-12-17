#!/bin/bash
# Stage 223's scoring inside one CPU-only Run:ai job (rules in causal/stage223/NOTES.md): stage 212's 256 boxes read
# from their FLAIR components against their T1 components (R223a), and the per-box T1-FLAIR codes (stage 218's
# 160,000-step and stage 216's 80,000-step exports; which one R223b reads follows stage 218's verdicts) against the
# FLAIR read (R223b). Nothing per subject is written. Only score.json and rules.txt are meant to leave the cluster, each
# checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage223/job_s223.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage223
fail() { echo "$(date '+%F %T') stage 223 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage223:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 223 scoring on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage223"
[ -e "$O/score.json" ] && fail "adni/stage223/score.json already exists"
for f in "$A/stage218/score.json" "$A/stage216/score.json" "$A/stage212/parcels212.npz" "$D/stage223/stage212_score.json" \
         "$D/stage223/stage156_score.json"; do
    [ -s "$f" ] || fail "missing $f"
done
sets=()
for s in 42 1 2; do
    for L in 160k 80k; do
        f=$A/stage218/exports/s${s}_160k.npz
        [ "$L" = 80k ] && f=$A/stage216/exports/s${s}_80k.npz
        [ -s "$f" ] || fail "missing $f"
        sets+=(--set "s${s}_$L=$f:t1" --set "s${s}_${L}_flair=$f:flair" --set "s${s}_${L}_mean=$f:mean")
    done
done
python -c "import region_adni as R, crop_gate, score179, score212, score213, score218, score223
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert crop_gate.__file__.endswith('/stage156/crop_gate.py'), crop_gate.__file__
assert score179.__file__.endswith('/stage179/score179.py'), score179.__file__
assert score212.__file__.endswith('/stage212/score212.py'), score212.__file__
assert score213.__file__.endswith('/stage213/score213.py'), score213.__file__
assert score218.__file__.endswith('/stage218/score218.py'), score218.__file__
assert score223.__file__.endswith('/stage223/score223.py'), score223.__file__
assert R.BANK_KEYS == {'T1': 't1', 'FLAIR': 'flair'}, R.BANK_KEYS
import sklearn; print('modules: stage156, 179, 212, 213, 218 and 223 as expected; scikit-learn', sklearn.__version__)" \
    || fail "modules"
python "$D/stage223/score223.py" "$O/score.json" "${sets[@]}" \
    --cached218 "$A/stage218/score.json" --cached216 "$A/stage216/score.json" \
    --work "$A/stage156/work" --bank "$A/bank_n4_96" --parcels "$A/stage212/parcels212.npz" \
    --cached212 "$D/stage223/stage212_score.json" --cached156 "$D/stage223/stage156_score.json" \
    --crops "$D/stage156/crops_anat.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score223.py exited with status $status and wrote no score.json"
python "$D/stage223/score223.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 223 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 223 DONE"
exit 0
