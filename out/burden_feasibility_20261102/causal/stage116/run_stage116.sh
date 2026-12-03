#!/bin/bash
# Stage 116 (rules in HANDOFF section 6, written 3 Dec about 15:40, before any result): the harder banks' existing codes
# read with stage 96's kernel readout (causal/stage96/nonlinear_complete.py measure, unchanged), one group at a time,
# nice -n 10. No training. Then summarize.py applies rule C.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage116
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
P=$D/causal/ssl_uni_jitter_nopatch_restail_t104_causal_nofield
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
groups=(
    "drawn13:${P}_abl_codebatch_predict1_c13_20k_a100:46 47 48 49 50 51 52 53 54 55"
    "quarter10:${P}_sections4_abl_codebatch_predict1_c10_20k_a100:56 57 58 59 60 61 62 63 64 65"
    "quarter11:${P}_sections4_abl_codebatch_predict1_c11_20k_a100:56 57 58 59 60 61 62 63 64 65"
    "quarter8:${P}_sections4_abl_codebatch_predict1_c8_20k_a100:56 57 58 59 60"
    "mainuni10:${P}_fixedpos_predict1_c10_20k_a100:36 37 38 39 40"
    "main10:${P}_fixedpos_abl_codebatch_predict1_c10_20k_a100:36 37 38 39 40 66 67 68 69 70 71 72 73 74 75"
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
"$PY" "$S/summarize.py" "$S" | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 116 DONE"
