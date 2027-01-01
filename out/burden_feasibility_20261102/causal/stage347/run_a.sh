#!/bin/bash
# Stage 347 part A (rules in NOTES.md, written first): stage 74's codes converted, then stage 99's three benchmark calls on every code. CPU only.
#   bash run_a.sh [test]     # test: one code, effects only, two tasks, in a temporary folder
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
cd "$S/../../../.."
D=out/burden_feasibility_20261102 C=out/burden_feasibility_20261102/causal S=out/burden_feasibility_20261102/causal/stage347
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
REF=$C/${P}c10_20k_a100_s66.npz
tag() { [ "$1" = 42 ] || echo "_s$1"; }
if [ "${1:-}" = test ]; then
    T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
    $PY $S/convert347.py "$T/t7_s3.npz=$C/stage89/pool74/${P}c7_20k_s3.npz" --ref $REF
    $PY -m eval.causal.tabular_benchmark --view each --learner rbf --effects-only --seeds 0 1 --bundles "t7_s3=$T/t7_s3.npz" "w10_s66=$REF" --out "$T/x.json"
    exit
fi
mkdir -p $S/bundles $S/logs
pairs=() B=()
for w in 4 5 6 7 8 9 10; do for s in 42 3 4; do pairs+=("$S/bundles/t${w}_s$s.npz=$C/stage89/pool74/${P}c${w}_20k$(tag $s).npz"); B+=("t${w}_s$s=$S/bundles/t${w}_s$s.npz"); done; done
$PY $S/convert347.py "${pairs[@]}" --ref $REF > $S/logs/convert.txt
for w in 16 24 32; do for s in 76 77 78 79 80; do B+=("w${w}_s$s=$C/${P}c${w}_20k_a100_s$s.npz"); done; done
for s in 66 67 68 69 70 71 72 73 74 75; do B+=("w10_s$s=$C/${P}c10_20k_a100_s$s.npz"); done
for s in 42 3 4; do for w in 12 16; do B+=("o${w}_s$s=$C/${P}c${w}_20k$(tag $s).npz"); done; done
for s in 42 2 3 4 5; do B+=("m8_s$s=$C/${P}c8_20k$(tag $s).npz"); done
for s in 6 7 8 9 10 11 12 13 14 15; do B+=("m8_s$s=$C/${P}c8_20k_a100_s$s.npz"); done
for b in "${B[@]}"; do [ -f "${b#*=}" ] || { echo "missing ${b#*=}"; exit 1; }; done
echo "$(date +%T) ${#B[@]} codes"
nice -n 10 $PY -m eval.causal.tabular_benchmark --view each --learner rbf --effects-only --bundles "${B[@]}" --out $S/tabular_rbf.json > $S/tabular_rbf.txt 2>&1 &
p1=$!
nice -n 10 $PY -m eval.causal.tabular_benchmark --view each --effects-only --bundles "${B[@]}" --out $S/tabular_linear.json > $S/tabular_linear.txt 2>&1 &
p2=$!
nice -n 10 $PY -m eval.causal.tabular_benchmark --view each --decoder rbf --bundles "${B[@]}" --out $S/tabular_rbfdecoder.json > $S/tabular_rbfdecoder.txt 2>&1 &
p3=$!
wait $p1; wait $p2; wait $p3
echo "$(date +%T) benchmark done"
nice -n 10 $PY $C/stage96/nonlinear_complete.py measure $S/a.json --refs $REF --codes "${B[@]}" > $S/a.txt 2>&1
echo "$(date +%T) completeness done"
$PY $S/summary347.py $S
echo "$(date +%T) STAGE 347 A DONE"
