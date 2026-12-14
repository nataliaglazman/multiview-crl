#!/bin/bash
# Stage 178, amendment A1, on the PC (rules in causal/stage178/NOTES.md, 11 Dec 21:18):
#   1. toy check A (n = 1,000, seeds 190-194; it decides);
#   2. toy check B (n = 431, ADNI's held-out size);
#   3. only if A passes, the five main D80 maps and the rules;
#   4. then the described maps (D80 at 40,000; B80 at 80,000).
# No remote step. Launch it detached from this file, so no shell holding the wait pattern stays its parent:
#   setsid nohup bash out/burden_feasibility_20261102/causal/stage178/run_amounts.sh \
#       >> out/burden_feasibility_20261102/causal/stage178/run_amounts.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage178
E=$D/causal/stage172/exports
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo $$ > $S/run_amounts.pid
step() { echo "$(date +%H:%M) $*"; }
# other heavy PC scoring; each pattern is bracketed so it cannot match a command line that merely contains it
heavy() { pgrep -f '[s]core\.py score|[n]onlinear_complete\.py|[s]tyle_audit\.py|[c]ausal_bundle\.py|[t]abular_benchmark|[b]lock_map\.py' > /dev/null; }
wait_turn() { while heavy; do step "waiting for other heavy scoring"; sleep 600; done; }
TOYS="$S/toy_amounts_n1000.json $S/toy_amounts_n431.json"
wait_turn
step "toy check A (n = 1,000)"
nice -n 10 $PY $S/block_amounts.py toy $S/toy_amounts_n1000.json --n 1000 --jobs 6 || { step "toy A failed to run"; exit 1; }
wait_turn
step "toy check B (n = 431)"
nice -n 10 $PY $S/block_amounts.py toy $S/toy_amounts_n431.json --n 431 --jobs 6 || { step "toy B failed to run"; exit 1; }
if ! grep -q '"check": "passes"' $S/toy_amounts_n1000.json; then
    $PY $S/block_amounts.py rules $S/map_amounts.json --toy $TOYS --summary $S/rules_amounts.txt > /dev/null
    step "TOY CHECK A FAILS: nothing is mapped and stage 178 closes ($S/rules_amounts.txt)"
    exit 0
fi
for seed in 166 167 168 169 170; do
    wait_turn
    nice -n 10 $PY $S/block_amounts.py map $S/map_amounts.json $E/d80_s${seed}_trained.npz --jobs 6 || exit 1
done
$PY $S/block_amounts.py rules $S/map_amounts.json --toy $TOYS --summary $S/rules_amounts.txt > /dev/null \
    && step "rules: $S/rules_amounts.txt"
for f in d80_s{166..170}_at40000 b80_s{166..170}_trained; do
    wait_turn
    nice -n 10 $PY $S/block_amounts.py map $S/map_amounts.json $E/$f.npz --jobs 6 || exit 1
done
$PY $S/block_amounts.py rules $S/map_amounts.json --toy $TOYS --summary $S/rules_amounts.txt > /dev/null
step "STAGE 178 A1 DONE: $S/rules_amounts.txt"
