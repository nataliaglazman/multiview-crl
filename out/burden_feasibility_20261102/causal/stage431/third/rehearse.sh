#!/bin/bash
# The scoring job script itself in a made-up checkout, with world431.py's made-up people.   bash rehearse.sh TRIAL_WORK WORK   (no stage 432 here: its part must fail alone; see rehearse432.sh)
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$(cd "$S/../.." && pwd); ROOT=$(cd "$C/../../.." && pwd) T=$1 W=$2 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
OLD=/data/natalia/stage406_trial/read/checkout  # a made-up checkout with the cluster's programs
M=$W/checkout; R=$M/$D; mkdir -p "$W/bin"; cp -rs "$OLD" "$M" || exit 1
rm -rf "$R/adni"; mkdir -p "$R/adni" "$R/stage431c"
for n in stage425; do rm -rf "$R/$n"; ln -s "$C/$n" "$R/$n"; done
for f in stage371/all371.py stage304/quick/bias304.py; do cp --remove-destination "$C/$f" "$R/$f"; done
cp "$S"/{NOTES_third.md,score431.py,recount431.py,recount432.py,job_431c.sh,job_432b.sh,job_both.sh} "$R/stage431c/"
cp -r "$T"/{stage425,stage431} "$R/adni/"; O=$R/adni/stage431c; X=$R/adni/stage431; rm -rf "$X"/{parts,bias,logs}; printf '{\n  "E5 finite": true\n}\n' > "$X/report.json"
J=$R/stage431c/job_431c.sh
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
"$PY" - "$J" "$R/adni" <<'P'
import hashlib, sys
from pathlib import Path
j, a = Path(sys.argv[1]), sys.argv[2]
L = j.read_text().splitlines()
for i, x in enumerate(L):
    if x.startswith("check $A/"):
        p = x.split()[1]; L[i] = f"check {p} {hashlib.sha256(Path(p.replace('$A', a)).read_bytes()).hexdigest()[:12]}"
j.write_text("\n".join(L).replace("--jobs 10", "--jobs 4").replace("--jobs 12", "--jobs 4").replace("--jobs 9", "--jobs 3") + "\n")
P
echo "SETTING ON: $(S425_STUDIES=3 bash "$J" main 2>&1 | tail -n 1)"
sed -i '/S425_STUDIES/d' "$J"; export S425_STUDIES=3
SECONDS=0; bash "$R/stage431c/job_both.sh" 2>&1 | cut -c1-300; echo "$SECONDS s"; ls "$O"
for f in rule bias older; do echo "== $f"; head -n 16 "$O/$f.txt" | cut -c1-220; done
sed -n '/FIRST LOOK/,/^READ/p' "$O/logs/read.log" | cut -c1-250; tail -n 3 "$O/logs/read.log" | cut -c1-250
for f in recount_older recount; do tail -n 6 "$O/logs/$f.log" | cut -c1-300; done
# a failed check must not stop the job, but move every verdict to people kept apart
"$PY" - "$O" <<'P'
import sys, numpy as np
f = sys.argv[1] + "/parts/p8_a1.npz"; d = dict(np.load(f)); d["checks"][0] = -1e-3; np.savez(f, **d)
P
rm -f "$O"/parts/together_*.npz "$O"/bias/p8_*.npz; echo "FORMULA SPOILT: $(bash "$J" main 2>&1 | tail -n 1)"; head -n 4 "$O/rule.txt" | cut -c1-300; head -n 1 "$O/bias.txt"; tail -n 2 "$O/logs/recount.log" | cut -c1-250
"$PY" - "$O" <<'P'
import sys, numpy as np
f = sys.argv[1] + "/older.json"; import json; d = json.load(open(f)); k = next(iter(d["leads"])); print(k); [x[3].__setitem__(0, x[3][0] + 1e-3) for x in d["leads"].values()]; json.dump(d, open(f, "w"))
P
(cd "$M" && export H=$D/stage431c && PYTHONPATH=$(eval "D=$D A=$D/adni; echo $(sed -n 's/^export PYTHONPATH=//p' "$J")") && export PYTHONPATH && echo "SPOILT the older table: $(python $H/recount431.py $D/adni/stage431c $D/adni older | tail -n 1)")
echo x >> "$R/stage431c/NOTES_third.md"; echo "SPOILT rules: $(bash "$J" main 2>&1 | tail -n 1)"; echo REHEARSAL DONE
