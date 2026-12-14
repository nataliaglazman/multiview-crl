#!/bin/bash
# Stage 166: after wait.sh (which copies the five runs back and writes 15 exports), scores rules S166 and T166 and the
# described measures, one heavy report at a time on the PC. Waits for wait.sh to end (polling every 10 minutes), then
# for other heavy reports to finish, then score.py score and rules. Started in the background after submission.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage166
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while pgrep -f "stage166/wait\.sh" > /dev/null; do sleep 600; done
grep -q "exports: 15 of 15" "$S/wait.log" || { echo "$(date +%H:%M) wait.sh ended without 15 exports: not scoring"; exit 1; }
while pgrep -f 'crop_readout\.py|region_adni\.py|parcel_map\.py|crop_rules\.py|region_map\.py|score_codes\.sh|nonlinear_complete\.py' > /dev/null; do
    sleep 300
done
echo "$(date +%H:%M) scoring"
nice -n 10 $PY $S/score.py score $S/score.json $S/exports --jobs 6 || { echo "scoring failed"; exit 1; }
$PY $S/score.py rules $S/score.json --summary $S/rules.txt
echo "$(date +%H:%M) stage 166 synthetic scored: $S/rules.txt"
