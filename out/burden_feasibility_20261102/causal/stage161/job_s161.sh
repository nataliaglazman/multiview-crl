#!/bin/bash
# Stage 161 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 8 Dec 15:07, amended 15:23, before any result).
# Reads stage 156's cached per-subject inputs (adni/stage156/work, read only); writes only
# adni/stage161. Only pairs.json (aggregates over subjects) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage161/job_s161.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage161
export PYTHONPATH=$D/stage161:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 161 on $(hostname)"
python -c "import pair_share as S, region_adni as R
for m in (S, R):
    assert m.__file__.endswith('/stage161/' + m.__name__ + '.py'), m.__file__
print('pair_share.py and region_adni.py, from stage161')"
echo "$(date '+%F %T') the pairs"
python "$D/stage161/pair_share.py" adni "$O/pairs.json" "$A/stage156/work" --jobs 16 > "$O/logs/pairs.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/pairs.json"; then echo "pairs.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 161 DONE"
