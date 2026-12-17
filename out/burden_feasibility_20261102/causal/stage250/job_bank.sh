#!/bin/bash
# Stage 250, step 1, inside one CPU-only Run:ai job (copied to out/burden_feasibility_20261102/stage250/ on the cluster;
# rules in causal/stage250/NOTES.md): grow_bank.py copies the main bank's 2,000 training subjects, renders 18,000 more
# with the same generator, and runs gates G1-G4. It only reads the main bank. A restarted pod picks up where it stopped.
# The job always exits 0 (Run:ai silently retries any other exit); its last line says READY or FAILED.
#   bash out/burden_feasibility_20261102/stage250/job_bank.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
NEW=$D/bank_causal_nofield_fixedpos_n20k
echo "$(date '+%F %T') stage 250 bank job on $(hostname); $(nproc) CPUs visible"
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$D/stage250/grow_bank.py" "$D/bank_causal_nofield_fixedpos" "$NEW" --train 20000 --workers "${WORKERS:-30}" --chunk 300
status=$?
if [ -s "$NEW/READY.json" ]; then
    echo "$(date '+%F %T') stage 250 bank READY"
else
    echo "$(date '+%F %T') stage 250 bank FAILED (grow_bank.py exited with status $status)"
fi
exit 0
