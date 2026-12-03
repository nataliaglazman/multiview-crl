#!/bin/bash
# Stage 116's extension (HANDOFF section 6, written 3 Dec about 15:59, before these groups ran): the same readout and
# rule C on the main bank's 8-unit codes (the recipe, stages 100, 110, 111) and stage 79's drawn-bank codes at 12, 14
# and 16 units. One group at a time, nice -n 10. No training.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage116
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
P=$D/causal/ssl_uni_jitter_nopatch_restail_t104_causal_nofield
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
TEN="6 7 8 9 10 11 12 13 14 15"
groups=(
    "main8recipe:${P}_fixedpos_abl_codebatch_predict1_c8_20k_a100:$TEN"
    "main8aninfonce:${P}_fixedpos_abl_codebatch_predict1_aninfonce_c8_20k_a100:$TEN"
    "main8plain:${P}_fixedpos_abl_plain_c8_20k_a100:$TEN"
    "main8euc:${P}_fixedpos_abl_codebatch_predict1_euc_c8_20k_a100:$TEN"
    "main8plaineuc:${P}_fixedpos_abl_plain_euc_c8_20k_a100:$TEN"
)
for g in "${groups[@]}"; do
    IFS=: read -r name prefix seeds <<< "$g"
    codes=()
    for s in $seeds; do codes+=("${name}_s$s=${prefix}_s$s.npz"); done
    for c in "${codes[@]}"; do [ -f "${c#*=}" ] || { echo "missing ${c#*=}"; exit 1; }; done
    [ -f "$S/$name.json" ] && { echo "$name already measured"; continue; }
    echo "$(date +%H:%M) $name: ${#codes[@]} codes"
    nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/$name.json" --refs "${codes[0]#*=}" \
        --codes "${codes[@]}" | tee "$S/$name.txt"
done
for w in 12 14 16; do
    name=drawn$w
    base=${P}_abl_codebatch_predict1_c${w}_20k
    codes=("${name}_s42=$base.npz" "${name}_s3=${base}_s3.npz" "${name}_s4=${base}_s4.npz")
    for c in "${codes[@]}"; do [ -f "${c#*=}" ] || { echo "missing ${c#*=}"; exit 1; }; done
    [ -f "$S/$name.json" ] && { echo "$name already measured"; continue; }
    echo "$(date +%H:%M) $name: 3 codes"
    nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/$name.json" --refs "${codes[0]#*=}" \
        --codes "${codes[@]}" | tee "$S/$name.txt"
done
echo "$(date +%H:%M) stage 116 extension DONE"
