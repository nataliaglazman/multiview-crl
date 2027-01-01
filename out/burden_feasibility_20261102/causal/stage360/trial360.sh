#!/bin/bash
# Stage 360: the whole program on made-up people, before it goes to the cluster.   bash trial360.sh WORK > mock.txt
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD C=$(dirname "$PWD") W=$1 P=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore PYTHONPATH=$S:$C/stage187:$C/stage90:$(dirname "$C"):$(dirname "$C")/../regional_pilot_20261028/shim:/tmp/effects_try
$P adni360.py mock "$W" && (cd "$C" && $P "$S/test360.py" "$W") && $P adni360.py run "$W" "$W/parts" --jobs "${JOBS:-6}" --quick && $P adni360.py join "$W/result.json" "$W/parts" --quick && $P adni360.py rule "$W/result.json" --out "$W/rule.txt" > /dev/null || { echo "MOCK FAILS"; exit 1; }
grep -v "found with fewer" "$W/rule.txt" | head -40 | cut -c1-260
$P - "$W/result.json" <<'EOT'
import json, sys
import numpy as np, adni360 as A
d = json.load(open(sys.argv[1])); m = d["made up"][f"0|{A.N}"]; bad = []
if A.per_run(m, ("C2", "T1"), 1).mean() < .6: bad.append("contrastive names too little, though the made-up codes hold the things")
if A.per_run(m, ("L", "T1"), 1).mean() < .95: bad.append("the measures don't name themselves")
if A.per_run(m, ("U2", "T1"), 1).mean() > A.per_run(m, ("C2", "T1"), 1).mean(): bad.append("single units ahead, though the made-up codes are mixed")
hip = [p for p in d["nature"] if p["group"] == "dementia" and p["code"].startswith("C2|T1")]
if not all(p["p"] <= .05 and p["name"] == "hippocampus" and p["fits"][2] < 0 for p in hip): bad.append(("dementia was made from the hippocampus", [(p["p"], p["name"]) for p in hip]))
print("MOCK", "FAILS " + str(bad) if bad else "PASSES")
EOT
