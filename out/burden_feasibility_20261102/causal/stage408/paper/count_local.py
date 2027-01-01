"""After stage 408, exploratory: stage 395's count for the codes whose per-measure bias is saved on this PC (group results only; everybody once). No new run."""
import json, sys
from pathlib import Path
import numpy as np
C = Path(__file__).resolve().parents[2]
L = json.loads((C / "stage371/measures371.json").read_text())["measures"]; NAMES = [m["name"] for m in L]; FAM = np.array([m["family"] for m in L])
KEEP = np.array([NAMES.index(n) for n in json.loads((C / "stage380/back/result.json").read_text())["names"]])
rows = json.loads((C / "stage395/rows_uncut_rc.json").read_text())
arms = {"region codes": [rows[f"Rc_{i}_side"] for i in range(3)], "SimCLR uncut": [rows["Sf_0_side"]]}
arms["whole-brain codes, seeds 42, 1, 2 (stage 406)"] = [{k: np.load(C / f"stage406/back/diagnose/code_c{s}_0_side.npz")[k][0] for k in ("bias", "price")} for s in (42, 1, 2)]
for a, runs in arms.items():
    p = np.array(runs[0]["price"])[KEEP]; b = np.array([r["bias"] for r in runs])[:, KEEP]; mid = np.median(b, 0); s = mid / p; f = FAM[KEEP]
    print(a, "halved", int((mid <= p / 2).sum()), "each run", [int((x <= p / 2).sum()) for x in b], {k: int((mid <= p / 2)[f == k].sum()) for k in dict.fromkeys(f)},
          "| share .48-.50:", int(((s > .48) & (s <= .5)).sum()), ".50-.52:", int(((s > .5) & (s <= .52)).sum()), "| .45-.50:", int(((s > .45) & (s <= .5)).sum()), ".50-.55:", int(((s > .5) & (s <= .55)).sum()),
          "| runs disagree:", int((((b <= p / 2).any(0)) & ~((b <= p / 2).all(0))).sum()))
r = json.loads((C / "stage371/out/result.json").read_text())["each"]; p = np.array(rows["Rc_0_side"]["price"])
for k, v in r.items():
    if "both scans; bias" in k:
        v = np.array(v); print("stage 371,", k, int((v[KEEP] <= p[KEEP] / 2).sum()))
m1 = np.median([np.load(C / f"stage406/back/diagnose/code_c{s}_0_side.npz")["bias"][0] for s in (42, 1, 2)], 0); print("my three against stage 371's R1:", np.abs(m1 - np.array(r["R1; both scans; bias"])).max(), "nothing adjusted per kind", {k: round(float(p[FAM == k].mean()), 3) for k in dict.fromkeys(FAM)})
