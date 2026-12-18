#!/bin/bash
# Stage 256's export of the adopted code inside one Run:ai CPU job (rule R256x, fixed in causal/stage256/NOTES.md on
# 18 Dec 13:37): export256.py trains one head per seed on the bank's training people from the first job's kept SimCLR
# box features, writes the codes of everyone in the bank in stage 218's form with the heads beside them, and accepts
# them only if they read level with the adopted cross-fitted code under the repaired reader W. No GPU is used. The
# codes and heads stay in adni/stage256/exports/ on the cluster. Only exports/score.json, exports/rules.txt and the log
# are meant to leave it, each checked for a subject ID first. The job always exits 0, so Run:ai never reruns it after a
# crash; its last line says DONE or FAILED. If the pod is moved and started again, an unfinished report and pending
# files of the earlier start are written over; a finished or stopped report never is, and no file under a final name.
#   bash out/burden_feasibility_20261102/stage256/job_s256x.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
KEPT=$A/stage256
O=$KEPT/exports
JOBS=${JOBS:-16}
fail() { echo "$(date '+%F %T') stage 256 export FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 256 export on $(hostname); $(nproc) CPUs visible, $JOBS workers"
export PYTHONPATH=$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -e "$O/score.json" ]; then
    kind=$(python -c "import json, sys
try:
    rep = json.load(open(sys.argv[1]))
    print('finished' if not isinstance(rep, dict) or 'verdict' in rep or 'stopped' in rep else 'unfinished')
except ValueError:
    print('unfinished')" "$O/score.json") || fail "cannot look at the earlier exports/score.json"
    [ "$kind" = unfinished ] || fail "adni/stage256/exports/score.json already holds a result"
    echo "$(date '+%F %T') an unfinished report of an earlier start of this job is there (the pod was moved?): starting over"
fi
[ -e "$O/rules.txt" ] && fail "adni/stage256/exports/rules.txt already exists"
for s in 42 1 2; do
    for f in "$O/s$s.npz" "$O/head_s$s.pt"; do [ -e "$f" ] && fail "$f already exists"; done
done
for f in "$KEPT/score.json" "$KEPT/reread/score.json" "$KEPT/simclr_box_features.npz" "$KEPT"/heads_s{42,1,2}.pt \
         "$A/stage212/parcels212.npz" "$A/stage156/work/inputs.npz" "$A/bank_n4_96/manifest.csv" \
         "$A/bank_n4_96/bank_meta.json"; do
    [ -s "$f" ] || fail "missing $f"
done
for split in train val test; do
    for k in t1 flair ids; do [ -s "$A/bank_n4_96/${split}_$k.npy" ] || fail "missing $A/bank_n4_96/${split}_$k.npy"; done
done
mkdir -p "$O" || fail "cannot create $O"
python -c "import export256, reread256, score256, heads256, score257, core257, core254, score252, core235, score235, score218, score212, score179, region_adni as R
for m, where in ((export256, '/stage256/'), (reread256, '/stage256/'), (score256, '/stage256/'), (heads256, '/stage256/'),
                 (score257, '/stage256/'), (core257, '/stage256/'), (core254, '/stage256/'), (score252, '/stage252/'),
                 (core235, '/stage235/'), (score235, '/stage235/'), (score218, '/stage218/'), (score212, '/stage212/'),
                 (score179, '/stage179/'), (R, '/stage156/')):
    assert where in m.__file__, (m.__name__, m.__file__)
assert heads256.UNITS == export256.UNITS == 32 and heads256.STEPS == 10000 and heads256.BATCH == 64, heads256.STEPS
assert export256.SEEDS == (42, 1, 2) and export256.MARGIN == 0.03 and export256.SPLITS == ('train', 'val', 'test')
assert core257.GAMMAS == (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1) and core257.MIN_FITS == 20, core257.GAMMAS
import sklearn, torch
print('modules as expected; scikit-learn', sklearn.__version__, 'torch', torch.__version__)" || fail "modules"

python "$D/stage256/export256.py" "$O/score.json" --bank "$A/bank_n4_96" \
    --work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --kept "$KEPT" --exports "$O" \
    --cached256 "$KEPT/score.json" --reread "$KEPT/reread/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs "$JOBS"
status=$?
[ -s "$O/score.json" ] || fail "export256.py exited with status $status and wrote no score.json"
# the report's own top-level key says whether a gate stopped it
stopped=$(python -c "import json, sys; print(int('stopped' in json.load(open(sys.argv[1]))))" "$O/score.json") \
    || fail "exports/score.json is not readable"
if [ "$status" != 0 ] && [ "$stopped" != 1 ]; then fail "export256.py exited with status $status"; fi
python "$D/stage256/export256.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
[ "$stopped" = 1 ] && echo "$(date '+%F %T') stage 256 export stops on a check (see rules.txt)"
echo "$(date '+%F %T') files in exports/: $(ls "$O" | tr '\n' ' ')"
echo "$(date '+%F %T') stage 256 export DONE"
exit 0
