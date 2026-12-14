#!/bin/bash
# Stage 178 on the PC (rules in causal/stage178/NOTES.md): waits for stage 172's scoring to end, runs the toy check,
# and only if it passes maps stage 172's D80 blocks at 80,000 (the rules), then the described maps.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage178
E=$D/causal/stage172/exports
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
heavy() { pgrep -f 'causal/stage172/wait.sh|causal/stage171/wait.sh|score\.py score|early_b80\.py|nonlinear_complete\.py|style_audit\.py|causal_bundle\.py|tabular_benchmark' > /dev/null; }
while heavy; do echo "$(date +%H:%M) waiting for other heavy scoring"; sleep 600; done
echo "$(date +%H:%M) toy check"
nice -n 10 $PY $S/block_map.py toy $S/toy.json --jobs 6 || { echo "toy failed to run"; exit 1; }
grep -q '"check": "passes"' $S/toy.json || { echo "TOY CHECK FAILS: nothing is mapped until the measure is amended"; exit 1; }
for seed in 166 167 168 169 170; do
    while heavy; do echo "$(date +%H:%M) waiting for other heavy scoring"; sleep 600; done
    nice -n 10 $PY $S/block_map.py map $S/map.json $E/d80_s${seed}_trained.npz --jobs 6 || exit 1
done
$PY $S/block_map.py rules $S/map.json --toy $S/toy.json --summary $S/rules.txt > /dev/null && echo "$(date +%H:%M) rules: $S/rules.txt"
for f in d80_s{166..170}_at40000 b80_s{166..170}_trained; do
    while heavy; do echo "$(date +%H:%M) waiting for other heavy scoring"; sleep 600; done
    nice -n 10 $PY $S/block_map.py map $S/map.json $E/$f.npz --jobs 6 || exit 1
done
$PY $S/block_map.py rules $S/map.json --toy $S/toy.json --summary $S/rules.txt > /dev/null
echo "$(date +%H:%M) STAGE 178 DONE: $S/rules.txt"
