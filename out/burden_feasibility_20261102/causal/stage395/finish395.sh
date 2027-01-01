#!/bin/bash
# Stage 395, after the uncut job: row 0 of its bias files, the count by the rules, the union over the 224.   bash finish395.sh
cd "$(dirname "$0")/.."; PY=/home/ng24/miniconda3/envs/monai_env/bin/python
source stage368/resources.sh
HAVE=$(ssh $HOST "cd $R/adni/stage395 && ls bias_*.npz" | sed 's/.npz//' | tr '\n' ' '); echo "uncut files: $HAVE"
[ -n "$HAVE" ] || exit 1
ssh $HOST "python3 - $R/adni/stage395 $HAVE" < stage395/row0.py > stage395/rows_uncut_raw.json || exit 1
$PY - <<'P'
import json
new = {k.replace("bias_", "") + "_0_side": v for k, v in json.load(open("stage395/rows_uncut_raw.json")).items()}
rc = {k: v for k, v in json.load(open("stage395/rows_cut.json")).items() if k.startswith("Rc_")}
json.dump(new, open("stage395/rows_uncut.json", "w")); json.dump(rc | new, open("stage395/rows_uncut_rc.json", "w"))
P
$PY stage395/count395.py count stage395/rows_uncut_rc.json stage395/count_uncut.json
$PY stage395/union395.py stage395/rows_cut.json stage395/rows_uncut.json
