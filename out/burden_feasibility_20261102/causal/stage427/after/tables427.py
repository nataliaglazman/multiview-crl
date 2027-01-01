"""Stage 427's readings as tables: r2-1mm-ae-small.csv (253 measures) and tests-1mm-ae-small.csv.   python tables427.py PARTS DRAWS_427   (group results only)"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
C = H.parent.parent
parts, d, e = Path(sys.argv[1]), np.load(sys.argv[2]), np.load(C / "stage421/back/draws.npz")
ARMS = {"contrastive small": "n", "autoencoder small": "b", "one match": "c", "autoencoder": "a", "16 regions": "r"}
M = json.loads((C / "stage371/measures371.json").read_text())["measures"]
x = {a: np.mean([1 - np.load(parts / f"{k}{s}.npz")["side"][0, :253] for s in (42, 1, 2)], 0) for a, k in ARMS.items()}
at = d["groups"].tolist().index("253, families alike")
draws = {a: (e if k == "r" else d)[f"{k}_side"][:, :, at] for a, k in ARMS.items()}
size = {f: sum(m["family"] == f for m in M) for f in {m["family"] for m in M}}
w = np.array([1 / (len(size) * size[m["family"]]) for m in M])
assert max(abs(float(x[a] @ w - draws[a][:, 0].mean())) for a in ARMS) < 1e-9
with open(H / "r2-1mm-ae-small.csv", "w", newline="") as f:
    o = csv.writer(f); o.writerow(["ADNI name", "FreeSurfer name", "kind", *ARMS])
    for i, m in enumerate(M):
        o.writerow([m["name"], m["what"], m["family"], *(f"{x[a][i]:.4f}" for a in ARMS)])
r = json.loads((Path(sys.argv[2]).parent / "result.json").read_text())
WORDS = {"n": "contrastive with small T1-FLAIR matches", "b": "autoencoder with own-scan small matches", "c": "contrastive, one match", "a": "autoencoder"}
with open(H / "tests-1mm-ae-small.csv", "w", newline="") as f:
    o = csv.writer(f); o.writerow(["scans", "comparison", "difference", "low", "high", "copies ahead", "verdict by the rule"])
    for how in ("side", "T1", "FLAIR"):
        for p, q in ("nb", "nc", "ba", "bc", "na", "ca"):
            g = r["gaps"][f"{how}; {WORDS[p]} minus {WORDS[q]}"]; v = g["253, families alike"]
            name = {k: a for a, k in ARMS.items()}
            o.writerow([{"side": "both"}.get(how, how), f"{name[p]} minus {name[q]}", *(f"{z:.4f}" for z in v), f"{sum(z > 0 for z in g['pairs'])} of 3", r["answer"] if (how, p + q) == ("side", "nb") else ""])
print({a: round(float(v[:, 0].mean()), 4) for a, v in draws.items()})
