#!/bin/bash
# Stage 149 (rules in HANDOFF section 6, 7 Dec about 14:20): the read map on stage 145 step B's bundles (M10, AE10,
# the floors, then C8), only if the ceiling passed (read_map.py score refuses otherwise), then the rules.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage149
B=$D/causal/stage145
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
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
echo "$(date '+%F %T') M10 AE10 floors start"
nice -n 10 "$PY" "$S/read_map.py" score "$S/read_map_codes.json" "${codes[@]}" --jobs 6 || exit 1
echo "$(date '+%F %T') C8 start"
nice -n 10 "$PY" "$S/read_map.py" score "$S/read_map_c8.json" "${c8[@]}" --jobs 6 || exit 1
"$PY" "$S/read_map.py" rules "$S/ceiling.json" "$S/read_map_codes.json" "$S/read_map_c8.json" \
    --summary "$S/read_map.txt" || exit 1
echo "$(date '+%F %T') rules written: $S/read_map.txt"
