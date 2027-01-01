"""Stage 311, described after the rules were read (22 Dec): the directions against age, sex, head size and the clinical
labels. Reads score.json (aggregates) only."""
import json
import re
import sys
from collections import Counter
from statistics import NormalDist

import numpy as np

sc = json.load(open(sys.argv[1] + "/score.json"))
nm = sc["names"]
lab, fam, cols = nm["labels"], np.array(nm["family"]), nm["columns"]
R, n = np.array(nm["r_held"]), np.array(nm["n_held"])
print(dict(Counter(fam.tolist())))
b1 = NormalDist().inv_cdf(1 - 0.05 / (2 * len(lab)))
b6 = NormalDist().inv_cdf(1 - 0.05 / (2 * len(lab) * 6))
print(f"|z| bound over {len(lab)} labels {b1:.2f}; over labels and one model's six directions {b6:.2f}")
want = re.compile(r"^(log ICV|age.*|sex.*|male|female|educ.*|apoe.*|wmh.*|WMHypo.*|mmse.*|csf.*|ptau.*|p_?tau.*|ab.*|gfap.*|nfl.*|bmi.*|"
                  r"diag.*|dx.*|cdr.*|adas.*|smok.*|hyper.*|amyloid.*|av45.*|cent.*|.*Hippocampus|.*LateralVentricle|"
                  r"field.*|micro.*|infarct.*|.*Putamen|TIV.*|eTIV.*)$", re.I)
cs = [c for c in cols if c.startswith("C1")]
z = np.abs(R) * np.sqrt(np.maximum(n - 3, 1))[:, None]
print(f"\n{'label':30s} {'family':20s}    n  " + " ".join(f"{c[3:]:>9s}" for c in cs))
for i, name in enumerate(lab):
    if want.match(name):
        print(f"{name[:29]:30s} {fam[i][:19]:20s} {n[i]:4d}  " + " ".join(
            f"{R[i, cols.index(c)]:+8.2f}{'*' if z[i, cols.index(c)] >= b1 else ' '}" for c in cs))
clinical = np.array(["FreeSurfer" not in f for f in fam])
print("\nlabels beyond the bound, per direction (all; clinical only; beyond the stricter bound)")
for j, c in enumerate(cols):
    print(f"  {c}: {int((z[:, j] >= b1).sum())}; {int(((z[:, j] >= b1) & clinical).sum())}; {int((z[:, j] >= b6).sum())}"
          f"   largest |r| {np.abs(R[:, j]).max():.2f}")
print("\nstrongest clinical labels per contrastive direction")
for c in cs:
    j = cols.index(c)
    order = np.argsort(-np.where(clinical, z[:, j], 0))[:5]
    print(f"  {c}: " + "; ".join(f"{lab[i]} {R[i, j]:+.2f}{'*' if z[i, j] >= b1 else ''} (n {n[i]})" for i in order))
print("\nseeds:", {k: {a: [round(x, 3) for x in sc["predicted_by"][k][a]["seeds"]] for a in ("C1 only", "A1 only")}
                   for k in sc["predicted_by"]})
print("T1 and FLAIR sharpness r", round(sc["sharpness"]["r_T1_FLAIR"], 2), "| job seconds", sc["seconds"])
