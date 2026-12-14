#!/bin/bash
# Stage 145 step B, revision 1 (HANDOFF section 6, 7 Dec about 13:15, written before this run): the same 38 bundles
# the as-written score read (taken from its JSONs), every code component above numerical zero kept. score.sh waits
# for this script to finish.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage145
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
inputs() {
    "$PY" - "$1" "$S" "$D/causal" <<'EOF'
import json
import os
import sys

for code in json.load(open(sys.argv[1]))["codes"]:
    here, there = (os.path.join(root, code["bundle"]) for root in sys.argv[2:4])
    print(here if os.path.exists(here) else there)
EOF
}
mapfile -t codes < <(inputs "$S/region_map_codes.json")
mapfile -t c8 < <(inputs "$S/region_map_c8.json")
mapfile -t c32 < <(inputs "$S/region_map_c32.json")
if [ ${#codes[@]} -ne 23 ] || [ ${#c8[@]} -ne 10 ] || [ ${#c32[@]} -ne 5 ]; then
    echo "the as-written inputs are not 23 + 10 + 5 bundles"
    exit 1
fi
echo "$(date '+%F %T') M10 AE10 floors start"
nice -n 10 "$PY" "$S/region_map.py" score "$S/region_map_r1_codes.json" "${codes[@]}" --jobs 6 --revision 1 || exit 1
echo "$(date '+%F %T') C8 start"
nice -n 10 "$PY" "$S/region_map.py" score "$S/region_map_r1_c8.json" "${c8[@]}" --jobs 6 --revision 1 || exit 1
echo "$(date '+%F %T') C32 start (map only)"
nice -n 10 "$PY" "$S/region_map.py" score "$S/region_map_r1_c32.json" "${c32[@]}" --jobs 6 --map-only \
    --revision 1 || exit 1
"$PY" "$S/region_map.py" rules "$S/region_map_r1_codes.json" "$S/region_map_r1_c8.json" "$S/region_map_r1_c32.json" \
    --summary "$S/region_map_r1.txt" || exit 1
echo "$(date '+%F %T') rules written: $S/region_map_r1.txt"
