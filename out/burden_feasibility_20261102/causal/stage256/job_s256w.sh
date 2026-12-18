#!/bin/bash
# Stage 256's re-read inside one Run:ai CPU job (fixed in causal/stage256/NOTES.md on 17 Dec 23:40): reread256.py reads the
# first job's kept SimCLR box features and heads again, with the old reader O and with stage 257's repaired reader W, and
# applies rule R256 unchanged to both. Nothing is trained and no GPU is used. Only reread/score.json, reread/rules.txt and
# the log are meant to leave the cluster, each checked for a subject ID first. The job always exits 0, so Run:ai never
# reruns it; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage256/job_s256w.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
KEPT=$A/stage256
O=$KEPT/reread
JOBS=${JOBS:-16}
fail() { echo "$(date '+%F %T') stage 256 re-read FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 256 re-read on $(hostname); $(nproc) CPUs visible, $JOBS workers"
export PYTHONPATH=$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -e "$O/score.json" ] && fail "adni/stage256/reread/score.json already exists"
for f in "$KEPT/score.json" "$KEPT/simclr_box_features.npz" "$KEPT"/heads_s{42,1,2}.pt "$A/stage212/parcels212.npz" \
         "$A/stage156/work/inputs.npz" "$A/bank_n4_96/manifest.csv" "$A/bank_n4_96/bank_meta.json" \
         "$A/bank_n4_192/bank_meta.json" "$A"/stage218/exports/s{42,1,2}_160k.npz; do
    [ -s "$f" ] || fail "missing $f"
done
for b in bank_n4_96 bank_n4_192; do
    for split in train val test; do
        for k in t1 flair ids; do [ -s "$A/$b/${split}_$k.npy" ] || fail "missing $A/$b/${split}_$k.npy"; done
    done
done
mkdir -p "$O" || fail "cannot create $O"
python -c "import reread256, score256, heads256, score257, core257, core254, score252, core235, score235, score223, score218, score212, score190, score179, region_adni as R
for m, where in ((reread256, '/stage256/'), (score256, '/stage256/'), (heads256, '/stage256/'), (score257, '/stage256/'),
                 (core257, '/stage256/'), (core254, '/stage256/'), (score252, '/stage252/'), (core235, '/stage235/'),
                 (score235, '/stage235/'), (score223, '/stage223/'), (score218, '/stage218/'), (score212, '/stage212/'),
                 (score190, '/stage190/'), (score179, '/stage179/'), (R, '/stage156/')):
    assert where in m.__file__, (m.__name__, m.__file__)
assert R.COMPONENTS == score252.COMPONENTS == 64, R.COMPONENTS
assert core257.GAMMAS == (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1) and core257.MIN_FITS == 20, core257.GAMMAS
import sklearn, torch
print('modules as expected; scikit-learn', sklearn.__version__, 'torch', torch.__version__)" || fail "modules"

python "$D/stage256/reread256.py" "$O/score.json" --bank "$A/bank_n4_96" --bank1 "$A/bank_n4_192" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --codes218 "$A/stage218/exports" --kept "$KEPT" \
    --cached256 "$KEPT/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs "$JOBS"
status=$?
[ -s "$O/score.json" ] || fail "reread256.py exited with status $status and wrote no score.json"
# the report's own top-level key says whether a gate stopped it (the first job's script matched the word anywhere)
stopped=$(python -c "import json, sys; print(int('stopped' in json.load(open(sys.argv[1]))))" "$O/score.json") \
    || fail "reread/score.json is not readable"
if [ "$status" != 0 ] && [ "$stopped" != 1 ]; then fail "reread256.py exited with status $status"; fi
python "$D/stage256/reread256.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
[ "$stopped" = 1 ] && echo "$(date '+%F %T') stage 256 re-read stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 256 re-read DONE"
exit 0
