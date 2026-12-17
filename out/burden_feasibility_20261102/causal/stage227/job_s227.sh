#!/bin/bash
# Stage 227 inside one CPU-only Run:ai job (rules in causal/stage227/NOTES.md): the 2 mm bank's FLAIR half rebuilt from
# stage 224's aligned FLAIRs (bank227.py -> adni/bank_n4_96_coreg, then residual_bank.py), and stage 223's FLAIR read
# redone on it (score227.py). Nothing per subject leaves the cluster: only bank.json, score.json, rules.txt and the log
# are meant to, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage227/job_s227.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage227
NEW=$A/bank_n4_96_coreg
DATA=/nfs/home/nglazman/data
fail() { echo "$(date '+%F %T') stage 227 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage227:$D/stage223:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# the image has no SimpleITK; the user site on /nfs that runai_job.sh installed it into (2.5.8) is what N4 used
export PYTHONUSERBASE=${PYTHONUSERBASE:-/nfs/home/nglazman/.pyuser/py312}
echo "$(date '+%F %T') stage 227 on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage227"
[ -e "$O/score.json" ] && fail "adni/stage227/score.json already exists"
for f in "$A/stage223/score.json" "$D/stage223/stage156_score.json" "$A/stage212/parcels212.npz" \
         "$DATA/ADNI_flair_on_t1/held_back_A1.txt" /nfs/home/nglazman/nmpevqvae/labels_cleaned_3class_demog.csv; do
    [ -s "$f" ] || fail "missing $f"
done
sets=()
for s in 42 1 2; do
    f=$A/stage218/exports/s${s}_160k.npz
    [ -s "$f" ] || fail "missing $f"
    sets+=(--set "s${s}=$f:t1" --set "s${s}_flair=$f:flair" --set "s${s}_mean=$f:mean")
done
python -c "import adni_bank, bank227, region_adni as R, crop_gate, score179, score212, score213, score218, score223, score227
assert adni_bank.__file__.endswith('$D/adni_bank.py'), adni_bank.__file__
assert bank227.__file__.endswith('/stage227/bank227.py'), bank227.__file__
assert score227.__file__.endswith('/stage227/score227.py'), score227.__file__
assert score223.__file__.endswith('/stage223/score223.py'), score223.__file__
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert R.BANK_KEYS == {'T1': 't1', 'FLAIR': 'flair'}, R.BANK_KEYS
import sklearn, SimpleITK; print('modules as expected; scikit-learn', sklearn.__version__, 'SimpleITK', SimpleITK.Version_VersionString())" \
    || fail "modules"

if [ ! -e "$NEW/bank_meta.json" ]; then
    [ -e "$NEW" ] && fail "$NEW exists without bank_meta.json (a partial build)"
    BANK_WORKERS=30 python "$D/stage227/bank227.py" "$NEW" --old "$A/bank_n4_96" \
        --original-root "$DATA/ADNI_stripped_masks" --aligned-root "$DATA/ADNI_flair_on_t1" \
        --labels /nfs/home/nglazman/nmpevqvae/labels_cleaned_3class_demog.csv \
        --held-back "$DATA/ADNI_flair_on_t1/held_back_A1.txt" --summary "$O/bank.json" --workers 30
    [ -s "$NEW/bank_meta.json" ] || fail "bank227.py wrote no bank (see bank.json)"
fi
if [ ! -s "$NEW/test_flair_res.npy" ]; then
    python "$D/residual_bank.py" "$NEW" t1 flair || fail "residual_bank.py"
fi
echo "$(date '+%F %T') bank and residuals in place"

python "$D/stage227/score227.py" "$O/score.json" "${sets[@]}" \
    --old-bank "$A/bank_n4_96" --new-bank "$NEW" \
    --cached223 "$A/stage223/score.json" --cached156 "$D/stage223/stage156_score.json" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --crops "$D/stage156/crops_anat.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score227.py exited with status $status and wrote no score.json"
python "$D/stage227/score227.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/bank.json" "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 227 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 227 DONE"
exit 0
