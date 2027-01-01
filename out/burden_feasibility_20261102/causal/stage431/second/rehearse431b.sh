#!/bin/bash
# The scoring job script itself in a made-up checkout, with trial431.sh's made-up people.   bash rehearse431b.sh TRIAL_WORK WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$(cd "$S/../.." && pwd); ROOT=$(cd "$C/../../.." && pwd) T=$1 W=$2 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
OLD=/data/natalia/stage406_trial/read/checkout  # a made-up checkout with the cluster's programs
M=$W/checkout; R=$M/$D; mkdir -p "$W/bin"; cp -rs "$OLD" "$M" || exit 1
rm -rf "$R/adni"; mkdir -p "$R/adni" "$R/stage431b"
for n in stage425; do rm -rf "$R/$n"; ln -s "$C/$n" "$R/$n"; done
for f in stage371/all371.py stage304/quick/bias304.py; do cp --remove-destination "$C/$f" "$R/$f"; done
cp "$S"/{NOTES_second.md,score431.py,recount431.py,job_score431.sh} "$R/stage431b/"
cp -r "$T"/{stage425,stage431} "$R/adni/"; O=$R/adni/stage431b; X=$R/adni/stage431; rm -rf "$X"/{parts,bias,logs}; echo made > "$X/report.json"
J=$R/stage431b/job_score431.sh
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
"$PY" - "$J" "$R/adni" <<'P'
import hashlib, sys
from pathlib import Path
j, a = Path(sys.argv[1]), sys.argv[2]
L = j.read_text().splitlines()
for i, x in enumerate(L):
    if x.startswith("check $A/"):
        p = x.split()[1]; L[i] = f"check {p} {hashlib.sha256(Path(p.replace('$A', a)).read_bytes()).hexdigest()[:12]}"
j.write_text("\n".join(L).replace("--jobs 10", "--jobs 3").replace("--jobs 9", "--jobs 3") + "\n")
P
run() { bash "$J" 2>&1 | tail -n "${1:-1}" | cut -c1-300; }
echo "NO EXPORT: $(run)"
printf '{\n  "E5 finite": true\n}\n' > "$X/report.json"; sed -i "s/^check .A.stage431.report.json .*/check \$A\/stage431\/report.json $(sha256sum "$X/report.json" | cut -c1-12)/" "$J"
echo "SETTING ON: $(S425_STUDIES=3 run)"
sed -i '/S425_STUDIES/d' "$J"; export S425_STUDIES=3
SECONDS=0; run 9; echo "$SECONDS s"; ls "$O"; head -9 "$O/rule.txt" | cut -c1-200
echo sub-1234 >> "$O/logs/read.log"; rm "$O/parts/code_c1_old.npz"; echo "AGAIN: $(run)"
echo x >> "$R/stage431b/NOTES_second.md"; echo "SPOILT rules: $(run)"; echo REHEARSAL DONE
