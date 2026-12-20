#!/bin/bash
# Stage 276's preparation (rules in causal/stage276/NOTES.md), one Run:ai CPU job (multiview-crl image): the near-duplicate
# scan and kept list (gate N), the 1 mm extra bank from stage 246's chain outputs, gate O, and the digests the trainer
# will print (gate E). Run inside Run:ai from the checkout:
#   bash out/burden_feasibility_20261102/stage276/job_prep276.sh WORKERS
# Ends with "stage 276 PREP DONE" or "stage 276 PREP FAILED: ..." and exits 0, so a crash shows in the log rather than
# as a silent Run:ai retry. Per-person files stay under adni/stage276/ on the cluster; prep.json holds aggregates only.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage276
W=${1:?usage: job_prep276.sh WORKERS}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
# the image has no SimpleITK (N4): the user site on /nfs that the bank's own N4 used (stage 246's bank step)
export PYTHONUSERBASE=${PYTHONUSERBASE:-/nfs/home/nglazman/.pyuser/py312}
export PYTHONPATH=$D/stage276:$D/stage246:$D:out/regional_pilot_20261028/shim:.
finish() { echo "$(date '+%F %T') stage 276 PREP $1"; exit 0; }
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 276 prep on $(hostname); prep276.py $(sha256sum $D/stage276/prep276.py | cut -c1-12)"
[ "$(sha256sum $D/stage276/prep276.py | cut -c1-12)" = 70b6a8b39472 ] || finish "FAILED: prep276.py is not 70b6a8b39472"
[ "$(sha256sum $D/stage276/warm.py | cut -c1-12)" = 7722db0a2a5e ] || finish "FAILED: warm.py is not 7722db0a2a5e"
[ "$(sha256sum $D/stage246/extra246.py | cut -c1-12)" = 4a3cecda7629 ] || finish "FAILED: extra246.py changed"
python -c "import adni_bank, extra246, warm, SimpleITK
assert warm.__file__.endswith('/stage276/warm.py'), warm.__file__
print('modules', adni_bank.__file__, extra246.__file__, warm.__file__, 'SimpleITK', SimpleITK.Version_VersionString())" \
    || finish "FAILED: imports"
if [ ! -s "$O/extra_keep.npy" ]; then
    OMP_NUM_THREADS=$W OPENBLAS_NUM_THREADS=$W MKL_NUM_THREADS=$W python "$D/stage276/prep276.py" dups "$O" \
        --extra "$A/stage246/extra/bank" --bank "$A/bank_n4_96" || finish "FAILED: dups exit $?"
fi
if [ ! -s "$O/extra192/bank_meta.json" ]; then
    rm -rf "$O/extra192"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$D/stage276/prep276.py" bank192 "$O" \
        --stage246 "$A/stage246/extra" --reference "$A/bank_n4_192" --workers "$W" || finish "FAILED: bank192 exit $?"
fi
python "$D/stage276/prep276.py" gate-o "$O" --extra "$A/stage246/extra/bank" || finish "FAILED: gate-o exit $?"
python "$D/stage276/prep276.py" digests "$O" --extra "$A/stage246/extra/bank" || finish "FAILED: digests exit $?"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/prep.json"; then finish "FAILED: prep.json holds a subject ID"; fi
finish DONE
