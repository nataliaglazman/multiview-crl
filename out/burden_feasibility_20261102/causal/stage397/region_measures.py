"""Stage 397, step b: which FreeSurfer measures lie mainly (more than half of the structure's voxels) in each of the six left regions, and, for the right twins, in the same region
flipped about the midline. The left shares are stage 320's table (homes.json); the right ones are counted by the same functions on the flipped map. Averages over 100 people only.
    python region_measures.py measures397.json"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

C = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(C / "stage320"), str(C.parent)]
import homes320 as H

LEFT = (3, 4, 7, 9, 12, 15)
TOTALS = "CorticalGM CorticalWM LeftCorticalGM RightCorticalGM LeftCorticalWM RightCorticalWM LeftHemisphereWM RightHemisphereWM SubcorticalGM SupraTentorial TotalGM".split()
geo = np.load(C / "stage330/maps330.npz")["GEO16"]
flip = np.roll(np.flip(geo, 0), 1, 0)  # voxel i goes to 96 - i
flip[0] = -1
table = json.loads((C / "stage320/homes.json").read_text())["structures"]
pattern, region, _ = H.neighbourhoods(flip)
sets = H.label_sets(H.atlas())
paths = sorted(H.SEGS.glob("*/*_seg.nii.gz"))
pick = np.sort(np.random.default_rng(320).choice(len(paths), 100, replace=False))
t = np.array(Parallel(n_jobs=4)(delayed(H.count)(paths[i], pattern, len(region)) for i in pick), dtype=float)
share = {}
for name, ids in sets.items():
    x = t[:, :, ids].sum(2)
    x = x[x.sum(1) > 0]
    share[name] = ((x / x.sum(1, keepdims=True)) @ region)[:, :16].mean(0)
m = json.loads((C / "stage371/measures371.json").read_text())["measures"]
code = {x["what"]: x["name"] for x in m}
out = {"rule": "left: share of the structure in the left region over .5; right: read only if its share in the flipped region is over .5 too", "totals left out of the predictors": [code[w] for w in TOTALS if w in code], "regions": {}}
for g in LEFT:
    rows = []
    for w, c in code.items():
        s, _, kind = w.partition(" ")
        if s.startswith("Left") and s in table and table[s]["share"][g] > 0.5:
            tw = "Right" + w[4:]
            rows.append({"what": w[4:], "left": c, "right": code.get(tw), "share left": table[s]["share"][g], "share right": (r := round(float(share["Right" + s[4:]][g]), 4)), "read right": r > 0.5})
    out["regions"][f"g{g:02d}"] = rows
    print(f"g{g:02d}", len(rows), [(r["what"], r["share left"], r["share right"]) for r in rows if " area" not in r["what"] and " thick" not in r["what"]], "no twin:", [r["what"] for r in rows if not r["right"]])
print("totals:", out["totals left out of the predictors"])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
