#!/bin/bash
# Stage 92 A' (described only; the user asked 30 Nov about 18:35, after A was read): the 11-unit codes charted at 6
# units as well, exactly as score_a.sh charted them at 7-10, so the label-free width's reading is no longer open below
# 7. Then a6.txt: per code, each width's worst-direction bound and total rebuild loss (the sum over directions), whether
# the chart holds, and the worst-direction rule's reading over 6-10 units.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage92
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1_c11_20k_a100
test ! -e "$S/chart_c11_scb_u6.json" || { echo "chart_c11_scb_u6.json exists"; exit 1; }
runs=()
for seed in 56 57 58 59 60 61 62 63 64 65; do runs+=("u6_c11_scb_s$seed=${P}_s$seed"); done
echo "$(date +%H:%M) chart 6"
"$PY" "$D/chart_check.py" "$S/chart_c11_scb_u6.json" --units 6 --certificate --save --runs "${runs[@]}" \
    > "$S/chart_c11_scb_u6.txt" 2>&1
"$PY" - "$S" > "$S/a6.txt" << 'EOF'
import json
import sys
from pathlib import Path

import adni_width as AW
import section_complete as SC

S = Path(sys.argv[1])
rows = SC.chart_rows(sorted(S.glob("chart_c11_scb_u*.json")))
done = json.loads((S / "section_complete.json").read_text())["codes"]
total = {}
for p in sorted(S.glob("chart_c11_scb_u*.json")):
    for key, r in json.loads(p.read_text()).items():
        total[key] = sum(r["certificate"]["per_direction"])
print("== S11cb charted at 6-10 units: worst-direction bound w, total rebuild loss T (sum over directions), H holds")
readings = []
for label in sorted(rows, key=lambda x: int(x.rsplit("_s", 1)[1])):
    c = rows[label]
    width, band = AW.band({u: x["bound"] for u, x in c.items()})
    state = "complete" if done[label]["complete"] else "holds" if done[label]["holds"] else "fails"
    if done[label]["complete"]:
        readings.append(width)
    print(
        f"  {label:12s} {state:8s} reads {width} (band {AW.fmt_band(band)}) | "
        + " | ".join(f"{u}:{'H' if x['holds'] else 'f'} w {x['bound']:.3f} T {total[x['key']]:.2f}" for u, x in sorted(c.items()))
    )
print(f"\nthe worst-direction rule over 6-10 units reads, in the five complete codes: {readings}")
EOF
cat "$S/a6.txt"
echo "$(date +%H:%M) stage 92 A' done"
