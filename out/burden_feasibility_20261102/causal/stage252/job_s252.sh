#!/bin/bash
# Stage 252 inside one Run:ai GPU job (rules in causal/stage252/NOTES.md): score252.py puts each subject's 1 mm T1
# through three frozen public pretrained 3D networks and their two random twins, reads stage 212's 256 boxes of their
# feature maps under stage 235's corrected readout, and applies rule R252 after gates G1 to G5. The features never leave
# the job's memory. Only score.json, rules.txt and the log are meant to leave the cluster, each checked for a subject ID
# first. The job always exits 0, so Run:ai never reruns it; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage252/job_s252.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage252
NETS=$D/stage252/networks
fail() { echo "$(date '+%F %T') stage 252 FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 252 on $(hostname); $(nproc) CPUs visible"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export PYTHONPATH=$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -e "$O/score.json" ] && fail "adni/stage252/score.json already exists"
for f in "$A/stage235/score.json" "$A/stage212/parcels212.npz" "$A/stage156/work/inputs.npz" "$A/bank_n4_96/manifest.csv" \
         "$A/bank_n4_96/bank_meta.json" "$A/bank_n4_192/bank_meta.json" "$NETS/parity252.json" \
         "$NETS"/{anatomix,anatomix_twin,mae,simclr,resenc_twin}.pt; do
    [ -s "$f" ] || fail "missing $f"
done
for b in bank_n4_96 bank_n4_192; do
    for split in train val test; do
        for k in t1 flair ids; do [ -s "$A/$b/${split}_$k.npy" ] || fail "missing $A/$b/${split}_$k.npy"; done
    done
done
mkdir -p "$O" || fail "cannot create $O"
python -c "import score252, nets252, anatomix_network, core235, score235, score223, score212, score190, score179, region_adni as R
for m, where in ((score252, '/stage252/'), (nets252, '/stage252/'), (anatomix_network, '/stage252/'),
                 (core235, '/stage235/'), (score235, '/stage235/'), (score223, '/stage223/'), (score212, '/stage212/'),
                 (score190, '/stage190/'), (score179, '/stage179/'), (R, '/stage156/')):
    assert where in m.__file__, (m.__name__, m.__file__)
assert R.COMPONENTS == score252.COMPONENTS == 64, R.COMPONENTS
import sklearn, torch
assert torch.cuda.is_available(), 'no GPU'
print('modules as expected; scikit-learn', sklearn.__version__, 'torch', torch.__version__)" || fail "modules"

python "$D/stage252/score252.py" "$O/score.json" --bank "$A/bank_n4_96" --bank1 "$A/bank_n4_192" --nets "$NETS" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --cached235 "$A/stage235/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score252.py exited with status $status and wrote no score.json"
if [ "$status" != 0 ] && ! grep -q '"stopped"' "$O/score.json"; then fail "score252.py exited with status $status"; fi
python "$D/stage252/score252.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 252 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 252 DONE"
exit 0
