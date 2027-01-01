"""Of the 245 measures, those that the whole-brain code does not halve: how many does at least one other code of the same scans halve?   python union395.py ROWS.json [MORE_ROWS.json ...]"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent
P = "/tmp/claude-9972/-home-ng24-projects-multiview-crl/61cfac41-d101-53ab-a337-bacd5d954ce3/scratchpad/check376/parts"   # stage 376's group averages, checked against its result.json on 28 Dec
info = json.loads((H / "stage371/measures371.json").read_text())["measures"]; N = [m["name"] for m in info]; F = np.array([m["family"] for m in info])
r371 = json.loads((H / "stage371/out/result.json").read_text()); r380 = json.loads((H / "stage380/back/result.json").read_text())
ix = np.array([N.index(n) for n in r380["names"]]); price = np.array(r380["each"]["nothing adjusted"]); kinds = list(dict.fromkeys(F[ix]))


def old(k):   # stage 376: the middle of its runs
    b = {}
    for f in glob.glob(f"{P}/bias_{k}_side_*.npz"):
        with np.load(f) as d:
            for j, n in enumerate(d["names"].astype(str)):
                b[n] = np.median(d["bias"][:, list(d["ways"]).index("a tenth"), 0, j])
    return np.array([b[n] for n in N])


halved = {k: np.array(r371["each"][f"{k}; both scans; bias"])[ix] <= price / 2 for k in ("R1e", "F16", "T40", "Ap")}
halved |= {k: old(k)[ix] <= price / 2 for k in ("FF", "FV")}
rows = {}
for f in sys.argv[1:]:
    rows |= json.loads(Path(f).read_text())
for a in dict.fromkeys(k.rsplit("_", 2)[0] for k in rows):
    halved["new " + a] = np.median([rows[k]["bias"] for k in rows if k.rsplit("_", 2)[0] == a], 0)[ix] <= price / 2
miss = ~halved["R1e"]
any_of = lambda names: int((np.any([halved[n] for n in names], 0) & miss).sum())
print("halved of 245:", {k: int(v.sum()) for k, v in halved.items()}, "| not halved by the whole brain:", int(miss.sum()))
print("paper's set: regions, regions + old SimCLR, two autoencoders:", any_of(["F16", "FV", "T40", "Ap"]), "| and a second copy of the regions:", any_of(["F16", "FF", "FV", "T40", "Ap"]))
alone = [k for k in halved if k in {f"new {x}{y}" for x in "SVMD" for y in ("", "f")}]
print("new set: regions, regions + new SimCLR, each public network alone, two autoencoders:", any_of(["F16", "new Rc+S", "T40", "Ap", *alone]), alone)
print("public networks alone:", any_of(alone))
for k in ("F16", *alone, "new Rc+S"):
    print(k, {str(f): f"{int(halved[k][F[ix] == f].sum())} of {int((F[ix] == f).sum())}" for f in kinds})
