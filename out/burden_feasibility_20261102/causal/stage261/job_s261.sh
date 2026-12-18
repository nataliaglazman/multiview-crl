#!/bin/bash
# Stage 261 inside a Run:ai job (rules in causal/stage261/NOTES.md): one CPU job, no GPU. Reads stage 218's three
# 160,000-step exports, the box map and the bank's voxels; writes adni/stage261/score.json and rules.txt. Only those two
# and the log are meant to leave, each checked for a subject ID first. The job always exits 0, so Run:ai never reruns
# it; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage261/job_s261.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
C=$D/stage261
O=$A/stage261
fail() { echo "$(date '+%F %T') stage 261 FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 261 on $(hostname); $(nproc) CPUs visible"
P=$C:
for s in 254 252 247 245 243 241 235 234 225 223 221 218 214 213 212 190 179 156 90; do P=$P$D/stage$s:; done
export PYTHONPATH=$P$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O" || fail "cannot make adni/stage261"
python -c "import core261, score261, core254, score223, score213, score212, region_adni as R, crop_gate
for m, k in ((core261, 261), (score261, 261), (core254, 254), (score223, 223), (score213, 213), (score212, 212),
             (R, 156), (crop_gate, 156)):
    assert f'/stage{k}/' in m.__file__, (m.__name__, m.__file__)
assert R.COMPONENTS == core261.K64 == 64 and score261.STAGE == 261 and core261.GAMMAS[-1] == 0.3
import sklearn, joblib; print('modules as expected; scikit-learn', sklearn.__version__, 'joblib', joblib.__version__)" \
    || fail "modules"
[ -e "$O/score.json" ] && fail "adni/stage261/score.json already exists"
python "$C/score261.py" run "$O/score.json" --bank "$A/bank_n4_96" --parcels "$A/stage212/parcels212.npz" \
    --exports "$A/stage218/exports" --margins "$C/margins.json" --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score261.py exited with status $status and wrote no report"
if [ "$status" != 0 ] && ! grep -q '"stopped"' "$O/score.json"; then fail "score261.py exited with status $status"; fi
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 261 stops on a gate"
python "$C/score261.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') stage 261 DONE"
exit 0
