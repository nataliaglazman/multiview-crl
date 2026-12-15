#!/bin/bash
# Stage 211 (rules in causal/stage211/NOTES.md), inside one Run:ai GPU job: 3DINO-ViT, frozen (pretrained and three
# random-weight twins), on the 2 mm bank's T1, read through stage 156's GEO16 parcels with stage 156's readout, then the
# rules. Tokens never leave memory; the 64-component features stay in adni/stage211/. Only score.json and rules.txt are
# meant to leave the cluster; each is checked for a subject ID first. The job always exits 0, so Run:ai never reruns
# it (stages 197 and 198's crash loop); its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage211/job_s211.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage211
S=$D/stage211
fail() { echo "$(date '+%F %T') stage 211 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
export PYTHONPATH=$S:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XFORMERS_DISABLED=1
echo "$(date '+%F %T') stage 211 on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for f in $S/score211.py $S/three_dino.py $S/3DINO/dinov2/models/vision_transformer.py $S/backbone/config.json \
         $S/stage156_score.json $D/stage156/region_adni.py $D/stage179/score179.py; do
    echo "  $(sha256sum "$f" | cut -c1-12) $f"
done
[ -e "$O/score.json" ] && fail "adni/stage211/score.json already exists"
python -c "import torch, sklearn, scipy, joblib, region_adni as R, score179, score211, three_dino
assert score211.__file__.endswith('/stage211/score211.py') and three_dino.__file__.endswith('/stage211/three_dino.py')
assert R.__file__.endswith('/stage156/region_adni.py') and score179.__file__.endswith('/stage179/score179.py')
assert torch.cuda.is_available(), 'no GPU'
print('modules: score211, three_dino, stage156 and stage179 as expected; torch', torch.__version__)" || fail "modules"
python "$S/score211.py" "$O/score.json" --work "$A/stage156/work" --bank "$A/bank_n4_96" \
    --cached156 "$S/stage156_score.json" --encoder "$S/backbone" --repo "$S/3DINO" --parity "$S/backbone/parity211.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 32 --device cuda --features-out "$O/features.npz"
status=$?
[ -s "$O/score.json" ] || fail "score211.py exited with status $status and wrote no score.json"
python "$S/score211.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 211 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 211 DONE"
exit 0
