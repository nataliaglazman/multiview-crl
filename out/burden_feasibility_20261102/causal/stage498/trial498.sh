#!/bin/bash
# The whole job on made-up people (lab PC), after stage 496's rehearsal (trial496.sh) has made their codes. Nothing of ADNI.   bash trial498.sh [JOBS]
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=/data/natalia/stage496_trial D=out/burden_feasibility_20261102
echo 600 > /proc/self/oom_score_adj; ulimit -c 0; umask 077
cd "$W/checkout" || exit 1
[ -s "$D/adni/stage496/local/code_A_2.npz" ] || { echo "run stage 496's rehearsal first"; exit 1; }
rm -rf "$W/checkout/$D/stage498" "$W/checkout/$D/adni/stage498"; mkdir -p "$D/stage498"
cp "$S"/{RULES.md,known.json,merged498.py,recount498.py,job498.sh} "$D/stage498/"
export PATH=$W/bin:$PATH S409_TRAIN=250 S496_TRIAL=1 S476_TRIAL=1 S498_JOBS=${1:-6}
"$W/bin/python" - "$D/adni" <<'END' || exit 1
import csv
import sys
from pathlib import Path
import numpy as np
A, r = Path(sys.argv[1]), np.random.default_rng(498)
who = np.load(A / "stage384/ids.npy").astype(str)
with np.load(A / "stage384/local/people.npz") as d: rows, y = d["rows"], d["y"]
sys.path.insert(0, "out/burden_feasibility_20261102/stage371"); sys.path.insert(0, "out/burden_feasibility_20261102/stage331")
import json
names = [m["name"] for m in json.loads(Path("out/burden_feasibility_20261102/stage371/measures371.json").read_text())["measures"]]
from graph331 import NODES
m = y[:, names.index(list(NODES.values())[2])]; z = (m - m.mean()) / m.std()
with open(A / "stage105/anchors.csv", newline="") as f: own = {q["subject"]: q for q in csv.DictReader(f)}
f = A / "stage173/tables/UCD_WMH_07Dec2026.csv"; f.unlink(missing_ok=True)   # a link into an older rehearsal: the link goes, not what it points to
with open(f, "w", newline="") as g:
    w = csv.writer(g); w.writerow(["PTID", "IMAGEUID", "EXAMDATE", "STATUS", "TOTAL_WMH"])
    for i, (k, v) in enumerate(zip(rows, z)):
        q = own.get(who[k])
        if q is None: continue
        image, state = q["flair_image_id"].lstrip("I"), "BAD FLAIR" if i % 25 == 3 else "COMPLETE"
        w.writerow([who[k], "999" if i % 20 == 7 else image, "2020-01-01", state, "" if i % 50 == 9 else round(float(np.exp(1 + .8 * v + .5 * r.normal())), 4)])
print("made-up people with a lesion row", sum(1 for _ in open(f)) - 1)
END
(cd "$D/stage498" && : > needs.txt && sha256sum RULES.md known.json merged498.py recount498.py job498.sh needs.txt > frozen.sha256)
bash "$D/stage498/job498.sh" 2>&1 | cut -c1-400
echo; head -14 "$D/adni/stage498/answer.txt" 2> /dev/null | cut -c1-330
