#!/bin/bash
# Stage 152 (rules in HANDOFF section 6, written 7 Dec about 18:20, before this code ran): the conditional read map.
# Waits for stage 151's run.sh (PID 3288517, started 18:02) and other heavy reports, then in the rules' order: the toy
# test; parity with stage 149; the ceiling (rule D1); M10, AE10, the floors and C8 (rule D2); step C's crop codes; part
# B on stage 151's parcels if part A's gate passes (M10 and the floor, rule D2p); the summary.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage152
B=$D/causal/stage145
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while kill -0 3288517 2>/dev/null || pgrep -f 'parcel_map\.py|stage145/score\.sh|chart_check\.py|causal_bundle\.py|pool_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|region_map\.py|crop_rules\.py|factor_map\.py|step_b_r1\.sh|read_map\.py|score_codes\.sh' > /dev/null; do
    sleep 120
done
C="nice -n 10 $PY $S/cond_map.py"
summary() {
    $C rules --summary "$S/summary.txt" --figure "$S/render/region_code_parcels.png"
}
gate() {
    "$PY" -c "
import json, sys
sys.path.insert(0, '$S')
import cond_map as C
sys.exit(0 if C.gate(json.load(open('$S/$1/ceiling.json')))[1] else 1)"
}
echo "$(date +%H:%M) the toy test"
nice -n 10 "$PY" "$S/test_cond_map.py" > "$S/test.txt" 2>&1 || {
    echo "$(date +%H:%M) the toy test fails: nothing is scored"
    exit 1
}
echo "$(date +%H:%M) parity with stage 149"
$C parity --jobs 3 || { echo "$(date +%H:%M) parity fails: nothing is scored"; exit 1; }
echo "$(date +%H:%M) the ceiling (rule D1)"
$C ceiling hand --jobs 3 || exit 1
if ! gate hand; then
    echo "$(date +%H:%M) the conditional map fails its ceiling: no code is read"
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
echo "$(date +%H:%M) M10, AE10, the floors and C8 (rule D2)"
$C score hand "$S/hand/codes.json" "${codes[@]}" "${c8[@]}" --jobs 6 || exit 1
summary > /dev/null
echo "$(date +%H:%M) step C's crop codes"
$C score hand "$S/hand/crops.json" "${crops[@]}" --jobs 6 || exit 1
summary > /dev/null
echo "$(date +%H:%M) part B: the ceiling on stage 151's parcels"
$C ceiling geometric --jobs 3 || exit 1
if gate geometric; then
    m10=()
    for f in "${codes[@]}"; do
        case "$(basename "$f")" in
            *_predict1_c10_*|floor_m10_*) m10+=("$f") ;;
        esac
    done
    if [ ${#m10[@]} -ne 13 ]; then
        echo "part B's inputs are not 10 M10 codes and 3 floors"
        exit 1
    fi
    echo "$(date +%H:%M) part B: M10 and the floor (rule D2p)"
    $C score geometric "$S/geometric/codes.json" "${m10[@]}" --jobs 6 || exit 1
else
    echo "$(date +%H:%M) part B: the conditional map fails its ceiling on the parcels: no code is read"
fi
summary
echo "$(date +%H:%M) stage 152 scored: $S/summary.txt"
