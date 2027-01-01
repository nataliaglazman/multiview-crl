#!/bin/bash
# Stage 347 A: stage 96's completeness readout on the 67 codes, in 8 lists at once (one list at a time was too slow), then joined into a.json.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S/../../../.."
S=out/burden_feasibility_20261102/causal/stage347 C=out/burden_feasibility_20261102/causal PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
REF=$C/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s66.npz
mapfile -t B < <($PY -c "
import json
for k, v in json.load(open('$S/tabular_rbf.json'))['arms'].items():
    if k.endswith(' / T1'): print(v['label'] + '=' + v['path'])")
[ "${#B[@]}" = 67 ]
pids=()
for i in 0 1 2 3 4 5 6 7; do
    L=(); for j in "${!B[@]}"; do [ $((j % 8)) = $i ] && L+=("${B[$j]}"); done
    nice -n 10 $PY $C/stage96/nonlinear_complete.py measure $S/logs/a_$i.json --refs $REF --codes "${L[@]}" > $S/logs/a_$i.txt 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
$PY -c "
import json
d = {}
for i in range(8): d.update(json.load(open(f'$S/logs/a_{i}.json')))
assert len(d) == 67
json.dump(d, open('$S/a.json', 'w'), indent=1)"
echo "$(date +%T) completeness done"
$PY $S/summary347.py $S
echo "$(date +%T) STAGE 347 A DONE"
