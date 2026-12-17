#!/bin/bash
# Stage 235's simulation on the PC (synthetic only; rules in causal/stage235/NOTES.md): 40 runs of the base setting and
# 20 of the strong-encoding setting, both target groups, all four designs; 6 workers, one thread each.
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage235
echo $$ > "$S/sim.pid"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
for b in 0 1 2 3; do
    $PY "$S/sim235.py" run "$S/sim.json" --runs 10 --jobs 6 --seed $((235000 + 10 * b)) --setting base || exit 1
done
for b in 0 1; do
    $PY "$S/sim235.py" run "$S/sim.json" --runs 10 --jobs 6 --seed $((236000 + 10 * b)) --setting strong_x || exit 1
done
$PY "$S/sim235.py" summary "$S/sim.json" > "$S/sim_summary.txt"
echo "SIM DONE $(date '+%F %T')"
