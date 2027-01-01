"""Weights for small and large structures: stage 402's groups (its size_reading.csv: at or below the family's median volume), the four kinds of measure counting alike, in stage 371's order."""
import csv
import json

import numpy as np

m = json.load(open("../stage371/measures371.json"))["measures"]
rows = {r["code"]: r for r in csv.DictReader(open("../stage402/size_reading.csv"))}
assert set(rows) == {x["name"] for x in m} and len(m) == 253
fam, vol = np.array([rows[x["name"]]["family"] for x in m]), np.array([float(rows[x["name"]]["mm3"]) for x in m])
assert len(set(fam)) == 4 and all({x["family"] for x, f in zip(m, fam) if f == g}.__len__() == 1 for g in set(fam))
small = np.array([v <= np.median(vol[fam == f]) for f, v in zip(fam, vol)])
w = {k: sum((s & (fam == f)) / (s & (fam == f)).sum() for f in sorted(set(fam))) / 4 for k, s in (("small structures", small), ("large structures", ~small))}
assert (small.sum(), (~small).sum()) == (127, 126) and all(abs(v.sum() - 1) < 1e-12 for v in w.values())
json.dump({k: v.tolist() for k, v in w.items()}, open("sizes422.json", "w"))
print("127 small, 126 large")
