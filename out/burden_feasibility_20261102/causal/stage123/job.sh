#!/bin/bash
# Stage 123 inside one Run:ai A100 job (rules in HANDOFF section 6, written 4 Dec about 11:35, before any result): five
# reconstruction runs side by side at one width (ae_bank.py, the recipe's encoder with one decoder per view), each with
# 3 CPU threads, as five recipe runs shared a job in stages 76 B and 97. Runs go to runs/, logs to logs/, as warm.py's.
#   bash out/burden_feasibility_20261102/stage123/job.sh UNITS SEED...
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
units=$1
shift
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
echo "$(date '+%F %T') stage 123 on $(hostname): $units units, seeds $*"
for seed in "$@"; do
    name=ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c${units}_20k_a100_s$seed
    python "$D/stage123/ae_bank.py" "$D/bank_causal_nofield_fixedpos" "$D/runs/$name" 20000 2000 \
        --content-units "$units" --seed "$seed" > "$D/logs/$name.log" 2>&1 &
done
wait
echo "$(date '+%F %T') stage 123 job done"
