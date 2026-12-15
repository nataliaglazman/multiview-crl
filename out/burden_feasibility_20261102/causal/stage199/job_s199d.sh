#!/bin/bash
# Stage 199, run 3's Run:ai copy (amendment A2: dense readout; same code and arguments as CREATE's job_s199c.sh), inside one Run:ai GPU job (rules in causal/stage199/NOTES.md): stage 131's 2 mm encoder (T1 view, 20-unit
# code) trained with FreeSurfer's MTL, DGM and VENT own parts as labels, five folds over stage 156's subjects, then the
# rules. Per-subject predictions stay in adni/stage199d/. Only score.json and rules.txt are meant to leave the cluster;
# each is checked for a subject ID first. The job always exits 0, so Run:ai never reruns it (stages 197 and 198's crash
# loop); its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage199d/job_s199d.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage199d
fail() { echo "$(date '+%F %T') stage 199 run 3 (Run:ai) FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
export PYTHONPATH=$D/stage199d:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "$(date '+%F %T') stage 199 run 3 (Run:ai) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for f in $D/warm.py $D/reference/flags.txt training/main_conv_synthetic.py models/multiview_encoder.py models/dense_readout.py; do
    echo "  $(sha256sum "$f" | cut -c1-12) $f"
done
[ -e "$O/score.json" ] && fail "adni/stage199d/score.json already exists"
python -c "import warm, region_adni as R, score179, supervise199, hashlib
assert warm.__file__.endswith('burden_feasibility_20261102/warm.py'), warm.__file__
assert hashlib.sha256(open(warm.__file__, 'rb').read()).hexdigest()[:12] == '69506dc92387', 'warm.py changed'
assert R.__file__.endswith('/stage156/region_adni.py') and score179.__file__.endswith('/stage179/score179.py')
assert supervise199.__file__.endswith('/stage199d/supervise199.py')
import models.dense_readout as DR
assert DR.__file__.endswith('models/dense_readout.py'), DR.__file__
assert hashlib.sha256(open(DR.__file__, 'rb').read()).hexdigest()[:12] == '156ce2a0aa70', 'dense_readout.py changed'
print('modules: the cluster warm.py (69506dc92387), dense_readout.py (156ce2a0aa70); stage156, stage179 and stage199d as expected')" || fail "modules"
python "$D/stage199d/supervise199.py" "$O/score.json" --work "$A/stage156/work" --bank "$A/bank_n4_96" \
    --cached156 "$D/stage199d/stage156_score.json" --preds "$O/predictions.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 16 --readout dense
status=$?
[ -s "$O/score.json" ] || fail "supervise199.py exited with status $status and wrote no score.json"
python "$D/stage199d/supervise199.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 199 run 3 (Run:ai) stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 199 run 3 (Run:ai) DONE"
exit 0
