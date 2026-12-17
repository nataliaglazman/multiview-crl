#!/bin/bash
# Stage 246's two-arm simulation on the PC (rules in NOTES.md, correction 1): the null (200 draws), check R (100),
# check M (100) and the first M plan, described (Mfine, 100); simulated data only. Then the margins and checks.
#   setsid nohup bash out/burden_feasibility_20261102/causal/stage246/run_sim246.sh > .../stage246/sim/run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage246
export PYTHONPATH=$S:$D/causal/stage240:$D/causal/stage187:$D/causal/stage219:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
W=${WORKERS:-12}
echo "$(date '+%F %T') stage 246 simulation, $W workers"
"$PY" "$S/sim246.py" draw "$S/sim/null.json" --scenario null --draws 200 --workers "$W"
"$PY" "$S/sim246.py" draw "$S/sim/check_R.json" --scenario R --draws 100 --workers "$W"
"$PY" "$S/sim246.py" draw "$S/sim/check_M.json" --scenario M --draws 100 --workers "$W"
"$PY" "$S/sim246.py" draw "$S/sim/described_Mfine.json" --scenario Mfine --draws 100 --workers "$W"
"$PY" "$S/sim246.py" margins "$S/sim/margins.json" "$S/sim/null.json" "$S/sim/check_R.json" "$S/sim/check_M.json" \
    > "$S/sim/margins.log"
echo "$(date '+%F %T') stage 246 simulation DONE"
