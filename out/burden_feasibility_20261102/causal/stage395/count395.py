"""Stage 395: how many of the 245 measures a code halves the bias of (rules: RULES.md).

    python count395.py check  ROWS.json            our sixteen regions: 52 of 245 again (within 2)
    python count395.py count  ROWS.json OUT.json   every code in ROWS.json, only after `check` passed
Per measure the middle of the runs, as in the count of stages 371, 376 and 380; "halved": the bias left is at most half of the measure's own bias with nothing adjusted."""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
NAMES = [m["name"] for m in json.loads((H.parent / "stage371/measures371.json").read_text())["measures"]]
FAMILY = np.array([m["family"] for m in json.loads((H.parent / "stage371/measures371.json").read_text())["measures"]])
r380 = json.loads((H.parent / "stage380/back/result.json").read_text())
KEEP = np.array([NAMES.index(n) for n in r380["names"]])
assert len(NAMES) == 253 and len(KEEP) == 245 == len(set(KEEP))


def numbers(rows, arm):
    runs = [v for k, v in sorted(rows.items()) if k.rsplit("_", 2)[0] == arm]
    b, p = np.array([r["bias"] for r in runs]), np.array(runs[0]["price"])
    mid, half = np.median(b, 0), lambda x: int((x[KEEP] <= p[KEEP] / 2).sum())
    fam = FAMILY[KEEP]
    return dict(runs=len(runs), halved=half(mid), each_run=[half(x) for x in b], mean_bias=float(mid.mean()), mean_nothing=float(p.mean()), at_most_10=int((mid <= .10).sum()), at_most_10_of_245=int((mid[KEEP] <= .10).sum()),
                by_kind={str(f): [int((mid[KEEP] <= p[KEEP] / 2)[fam == f].sum()), int((fam == f).sum())] for f in dict.fromkeys(fam)}), mid, p


rows = json.loads(Path(sys.argv[2]).read_text())
ours, mid, p = numbers(rows, "Rc")
saved = np.array(json.loads((H.parent / "stage371/out/result.json").read_text())["each"]["F16; both scans; bias"])
near = float(np.abs(mid - saved).max())
ok = abs(ours["halved"] - 52) <= 2 and near < 5e-4
print("CHECK", "PASSES" if ok else "FAILS", json.dumps(ours), f"largest distance from stage 371's saved bias of a measure: {near:.1e}; nothing adjusted, from stage 380's: {np.abs(p[KEEP] - np.array(r380['each']['nothing adjusted'])).max():.1e}")
if sys.argv[1] == "count":
    if not ok:
        sys.exit("the check has not passed")
    out = {a: numbers(rows, a)[0] for a in dict.fromkeys(k.rsplit("_", 2)[0] for k in rows)}
    for a, v in out.items():
        print(a, json.dumps(v))
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
