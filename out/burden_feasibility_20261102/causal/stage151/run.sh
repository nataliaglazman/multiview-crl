#!/bin/bash
# Stage 151 (rules in HANDOFF section 6, written 7 Dec about 17:55, before this code ran): crops placed without the
# factors. Waits for other heavy reports (stage 145's score.sh, which runs stage 149's C3), then in the rules' order:
# the parity check on the hand-drawn crops; step A on the 16 geometric parcels (rule A151); the ceiling (the gate);
# stage 145's step B codes and step C's crop codes (rule B151); step A on the described parcel sets; the summary.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage151
B=$D/causal/stage145
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while pgrep -f 'stage145/score\.sh|chart_check\.py|causal_bundle\.py|pool_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|region_map\.py|crop_rules\.py|factor_map\.py|step_b_r1\.sh|read_map\.py|score_codes\.sh' > /dev/null; do
    sleep 120
done
M="nice -n 10 $PY $S/parcel_map.py"
summary() {
    $M rules --summary "$S/summary.txt" --figure "$S/render/region_code.png"
}
described() {
    for set in covary geometric32; do
        [ -f "$S/$set/step_a.json" ] || $M stepa $set --jobs 6 || exit 1
    done
}
echo "$(date +%H:%M) parity check on the hand-drawn crops"
[ -f "$S/parcels_k32.npz" ] || $M parcels32 || exit 1
$M parity --jobs 6 || { echo "$(date +%H:%M) parity fails: nothing is scored"; exit 1; }
echo "$(date +%H:%M) step A on the geometric parcels"
$M stepa geometric --jobs 6 || exit 1
echo "$(date +%H:%M) the ceiling"
if ! $M ceiling geometric --jobs 6; then
    echo "$(date +%H:%M) no ceiling (fewer than 3 pieces, or an error): described sets and the summary only"
    described
    summary
    exit 0
fi
if ! "$PY" -c "
import json, sys
sys.path.insert(0, '$S')
import parcel_map as P
sys.exit(0 if P.gate(json.load(open('$S/geometric/ceiling.json')))[1] else 1)"; then
    echo "$(date +%H:%M) the map fails its ceiling on these parcels: no code is read"
    described
    summary
    exit 0
fi
inputs() {
    "$PY" - "$1" "$B" "$D/causal" <<'EOF'
import json
import os
import sys

for code in json.load(open(sys.argv[1]))["codes"]:
    here, there = (os.path.join(root, code["bundle"]) for root in sys.argv[2:4])
    print(here if os.path.exists(here) else there)
EOF
}
mapfile -t codes < <(inputs "$B/region_map_codes.json")
mapfile -t c8 < <(inputs "$B/region_map_c8.json")
if [ ${#codes[@]} -ne 23 ] || [ ${#c8[@]} -ne 10 ]; then
    echo "stage 145's inputs are not 23 + 10 bundles"
    exit 1
fi
crops=()
for s in 81 82 83 84 85; do
    crops+=("$B/ssl_crop4_restail_t104_causal_nofield_fixedpos_codebatch_c8x4_20k_a100_s$s.npz" "$B/floor_crop4_s$s.npz")
done
echo "$(date +%H:%M) M10, AE10, the floors and C8"
$M score geometric "$S/geometric/codes.json" "${codes[@]}" "${c8[@]}" --jobs 6 || exit 1
summary > /dev/null
echo "$(date +%H:%M) step C's crop codes"
$M score geometric "$S/geometric/crops.json" "${crops[@]}" --jobs 6 || exit 1
echo "$(date +%H:%M) step A on the described parcel sets"
described
summary
echo "$(date +%H:%M) stage 151 scored: $S/summary.txt, $S/render/region_code.png"
