#!/bin/bash
# Stage 240's null simulation on the PC (rules in NOTES.md): N0, then N1 at q = 6 (the stronger strength, the check),
# 200 draws each, then N1 at q = 1 (the weaker, described; 100 draws); simulated data only. Then the margins and
# checks.
#   nohup bash out/burden_feasibility_20261102/causal/stage240/run_noise240.sh > .../stage240/sim/run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage240
export PYTHONPATH=$S:$D/causal/stage187:$D/causal/stage219:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
W=${WORKERS:-10}
echo "$(date '+%F %T') stage 240 simulation, $W workers"
"$PY" "$S/noise240.py" draw "$S/sim/n0.json" --scenario N0 --draws 200 --workers "$W"
"$PY" "$S/noise240.py" draw "$S/sim/n1_q6.json" --scenario N1 --set q=6 --draws 200 --workers "$W"
"$PY" "$S/noise240.py" draw "$S/sim/n1_q1.json" --scenario N1 --set q=1 --draws 100 --workers "$W"
"$PY" "$S/noise240.py" margins "$S/sim/margins.json" "$S/sim/n0.json" "$S/sim/n1_q6.json" "$S/sim/n1_q1.json" \
    > "$S/sim/margins.log"
echo "$(date '+%F %T') stage 240 simulation DONE"
