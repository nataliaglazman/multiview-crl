#!/bin/bash
# Stage 239's measure inside one CPU-only Run:ai job (rules in causal/stage239/NOTES.md, the 16 Dec 16:20 amendment):
# per box and seed of stage 218's 160,000-step exports, the two views' noise ratio and GRIDE curve (twonn239.py
# measure). Nothing per subject is written: meas.json holds per-box numbers only and is checked for a subject ID before
# the job ends; it and the log are the only files meant to leave the cluster. The job always exits 0; its last line
# says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage239/job_measure239.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage239
fail() { echo "$(date '+%F %T') stage 239 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage239:$D/stage221:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 239 measure on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage239"
[ -e "$O/meas.json" ] && fail "adni/stage239/meas.json already exists"
for s in 42 1 2; do [ -s "$A/stage218/exports/s${s}_160k.npz" ] || fail "missing stage 218 export s$s"; done
for split in train val test; do [ -s "$A/bank_n4_96/${split}_ids.npy" ] || fail "missing bank ids ($split)"; done
python -c "import twonn239, score221
assert '/stage239/' in twonn239.__file__ and '/stage221/' in score221.__file__, (twonn239.__file__, score221.__file__)
import sklearn, scipy, joblib; print('modules as expected; scikit-learn', sklearn.__version__, 'scipy', scipy.__version__)" \
    || fail "modules"
python "$D/stage239/twonn239.py" measure "$O/meas.json.part" --exports "$A/stage218/exports" --bank "$A/bank_n4_96" \
    --jobs 8 || fail "the measure exited with status $?"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/meas.json.part"; then fail "meas.json holds a subject ID"; fi
mv "$O/meas.json.part" "$O/meas.json" || fail "cannot move meas.json into place"
echo "$(date '+%F %T') stage 239 DONE"
exit 0
