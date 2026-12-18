#!/bin/bash
# Stage 256 inside one Run:ai GPU job (rules in causal/stage256/NOTES.md): score256.py puts each person's 1 mm T1 and
# FLAIR through the frozen SimCLR encoder, averages its 4 mm map over stage 212's 256 boxes, trains small two-view heads
# on those averages (one per outer fold and seed, never on the people it is read on), reads the codes under stage
# 235's corrected readout and applies rule R256 after gates G1 to G5. The box features and the heads' weights stay in
# adni/stage256/ on the cluster. Only score.json, rules.txt and the log are meant to leave it, each checked for a subject
# ID first. The job always exits 0, so Run:ai never reruns it; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage256/job_s256.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage256
NETS=$D/stage252/networks
fail() { echo "$(date '+%F %T') stage 256 FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 256 on $(hostname); $(nproc) CPUs visible"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export PYTHONPATH=$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -e "$O/score.json" ] && fail "adni/stage256/score.json already exists"
for f in "$A/stage235/score.json" "$A/stage252/score.json" "$A/stage212/parcels212.npz" "$A/stage156/work/inputs.npz" \
         "$A/bank_n4_96/manifest.csv" "$A/bank_n4_96/bank_meta.json" "$A/bank_n4_192/bank_meta.json" \
         "$NETS/parity252.json" "$NETS/simclr.pt" "$A"/stage218/exports/s{42,1,2}_160k.npz; do
    [ -s "$f" ] || fail "missing $f"
done
for b in bank_n4_96 bank_n4_192; do
    for split in train val test; do
        for k in t1 flair ids; do [ -s "$A/$b/${split}_$k.npy" ] || fail "missing $A/$b/${split}_$k.npy"; done
    done
done
mkdir -p "$O" || fail "cannot create $O"
python -c "import score256, heads256, score252, nets252, core235, score235, score223, score218, score212, score190, score179, region_adni as R
for m, where in ((score256, '/stage256/'), (heads256, '/stage256/'), (score252, '/stage252/'), (nets252, '/stage252/'),
                 (core235, '/stage235/'), (score235, '/stage235/'), (score223, '/stage223/'), (score218, '/stage218/'),
                 (score212, '/stage212/'), (score190, '/stage190/'), (score179, '/stage179/'), (R, '/stage156/')):
    assert where in m.__file__, (m.__name__, m.__file__)
assert R.COMPONENTS == score252.COMPONENTS == 64, R.COMPONENTS
import sklearn, torch
assert torch.cuda.is_available(), 'no GPU'
print('modules as expected; scikit-learn', sklearn.__version__, 'torch', torch.__version__)" || fail "modules"

python "$D/stage256/score256.py" "$O/score.json" --bank "$A/bank_n4_96" --bank1 "$A/bank_n4_192" --nets "$NETS" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --cached235 "$A/stage235/score.json" \
    --cached252 "$A/stage252/score.json" --codes218 "$A/stage218/exports" --keep "$O" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score256.py exited with status $status and wrote no score.json"
if [ "$status" != 0 ] && ! grep -q '"stopped"' "$O/score.json"; then fail "score256.py exited with status $status"; fi
python "$D/stage256/score256.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 256 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 256 DONE"
exit 0
