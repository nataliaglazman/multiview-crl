#!/bin/bash
# Stage 184 inside one CPU-only Run:ai job (rules in causal/stage184/NOTES.md, written 11 Dec before any result on real
# codes): each training seed's code predicting every other seed's, for the 2 mm (20 and 64 units), 3 mm and 1 mm
# contrastive codes and autoencoders, cross-fitted over all subjects. seed_stability.py beside this script. Only
# adni.json and the logs (aggregates over subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage184/job_s184.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage184
export PYTHONPATH=$D/stage184:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 184 on $(hostname)"
python -c "import seed_stability as S
assert S.__file__.endswith('/stage184/seed_stability.py'), S.__file__
print('seed_stability.py from stage184')"
python "$D/stage184/seed_stability.py" adni "$O/adni.json" --adni "$A" > "$O/logs/adni.log" 2>&1
grep -E "^ADNI" "$O/logs/adni.log" | cut -c1-200 || true
for f in "$O/adni.json" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 184 DONE"
