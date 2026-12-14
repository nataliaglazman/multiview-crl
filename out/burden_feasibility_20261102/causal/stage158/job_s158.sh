#!/bin/bash
# Stage 158 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 8 Dec 13:58, before any result).
# Reads stage 156's cached per-subject inputs (adni/stage156/work, read only); writes its own work under
# adni/stage158/work. Only score.json (aggregates over subjects) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage158/job_s158.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage158
export PYTHONPATH=$D/stage158:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 158 on $(hostname)"
python -c "import shared_atrophy as S, region_adni as R
for m in (S, R):
    assert m.__file__.endswith('/stage158/' + m.__name__ + '.py'), m.__file__
print('shared_atrophy.py and region_adni.py, from stage158')"
echo "$(date '+%F %T') the score"
python "$D/stage158/shared_atrophy.py" score "$O/score.json" "$A/stage156/work" "$O/work" --jobs 16 > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 158 DONE"
