#!/bin/bash
# Stage 156: parity rerun at stage 149's thread count (2 BLAS threads per process, as stage149/score_codes.sh).
# The first parity (1 thread) differed from stage 149 only inside the 3-unit piece's subspace (same subspace, basis
# rotated; own and purity off by up to 1.4e-5; every recovered flag the same), and printed "passes" through a bug
# (a substring test read "matches" inside "mismatches"); the submission was stopped before anything was copied.
# Waits for run_pc.sh (part D) to release run.lock, then the tests, parity, and submit_s156.sh only if it passes.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage156
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9> "$S/run.lock"
echo "$(date '+%F %T') waiting for run_pc.sh to release the lock"
flock 9
echo "$(date '+%F %T') the tests"
nice -n 10 "$PY" -m unittest -q "$S/test_region_adni.py" > "$S/test2.txt" 2>&1 || {
    echo "$(date '+%F %T') the tests fail: nothing runs"
    exit 1
}
echo "$(date '+%F %T') parity (2 threads per process)"
mv "$S/parity" "$S/parity_1thread"
nice -n 10 "$PY" "$S/region_adni.py" parity "$S/parity" --jobs 4 > "$S/parity2.log" 2>&1
if grep -q "^parity: passes" "$S/parity/parity.txt" 2> /dev/null; then
    echo "$(date '+%F %T') parity passes: submitting the ADNI job"
    bash "$S/submit_s156.sh" > "$S/submit.log" 2>&1 || echo "$(date '+%F %T') submission refused (see $S/submit.log)"
else
    echo "$(date '+%F %T') parity fails (see $S/parity/parity.txt): nothing is submitted"
fi
