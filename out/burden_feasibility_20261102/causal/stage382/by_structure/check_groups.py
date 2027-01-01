"""Checks groups.csv with other code (nothing of groups.py, look.py or all371.py is imported), and counts the same for stage 382's scans with drawn spots.
   python check_groups.py PARTS_371 PARTS_382 OUT.csv
Both scans side by side, gentler adjustment ("a tenth"). Middle of three runs; 1,000 draws, each a resample of people with three runs drawn again (seed 344, stage 371's). One copy: people only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
what = {m["name"]: (m["what"], m["family"]) for m in json.loads((here.parents[1] / "stage371/measures371.json").read_text())["measures"]}
order = sorted(what)
pick = lambda test: np.array([test(*what[m]) for m in order], float)
even = lambda w: w / w.sum()
FAMILIES = sorted({f for _, f in what.values()})
WEIGHTS = {"Lateral ventricles": even(pick(lambda n, f: n.endswith("LateralVentricle") and "Inferior" not in n)), "Temporal horns": even(pick(lambda n, f: n.endswith("InferiorLateralVentricle"))),
           "Third ventricle": pick(lambda n, f: n == "ThirdVentricle"), "Fourth ventricle": pick(lambda n, f: n == "FourthVentricle"), "All six ventricle measures": even(pick(lambda n, f: n.endswith("Ventricle"))),
           "Hippocampus": even(pick(lambda n, f: n.endswith("Hippocampus"))), "All cortex measures": even(pick(lambda n, f: f.startswith("cortical"))), "All 253, families alike": sum(even(pick(lambda n, f, g=g: f == g)) for g in FAMILIES) / 4}
SIZES = dict(zip(WEIGHTS, (2, 2, 1, 1, 6, 2, 205, 253)))
assert all(int((w > 0).sum()) == SIZES[g] and abs(w.sum() - 1) < 1e-12 for g, w in WEIGHTS.items())
COMPARE = [("16 regions, 1 mm", 1, "F16", "Ap", True), ("Whole brain, 1 mm", 1, "R1e", "P1e", False), ("Whole brain, 2 mm, tuned autoencoder", 1, "Se", "T40", False), ("Whole brain, 2 mm", 1, "Se", "Qe", False),
           ("Scans with drawn spots, whole brain, 2 mm", 2, "C", "R", False)]
runs_of = np.random.default_rng(344).integers(0, 3, (1000, 3))


def table(folder, code):
    """runs x (1 + resamples) x measures, measures by name."""
    out = {}
    for i in range(18):
        with np.load(Path(folder) / f"bias_{code}_side_{i}.npz") as z:
            block = np.moveaxis(z["bias"][:, z["ways"].astype(str).tolist().index("a tenth")], -1, 0)
            out |= dict(zip(z["names"].astype(str), block, strict=True))
    assert sorted(out) == order
    return np.stack([out[m] for m in order], -1)


def middle(x, people_only):
    if people_only:
        return np.sort(x, 0)[len(x) // 2]
    return np.array([sorted(x[:, 0])[1]] + [sorted(x[r, d + 1])[1] for d, r in enumerate(runs_of)])


rows, codes = [], {}
for name, k, first, second, single in COMPARE:
    for c in (first, second):
        codes[c] = codes[c] if c in codes else table(sys.argv[k], c)
    for g, w in WEIGHTS.items():
        x, z = codes[first] @ w, codes[second] @ w
        x, z = (middle(v, single) for v in ((x[:1] if single else x), z))
        less = 100 * (z - x) / z
        rows.append((g, SIZES[g], name, x[0], z[0], less[0], *np.quantile(less[1:], (0.025, 0.975))))
with open(sys.argv[3], "w", newline="") as f:
    out = csv.writer(f)
    out.writerow("group,measures,comparison,bias contrastive,bias autoencoder,less bias %,low,high".split(","))
    out.writerows([*r[:3], *(f"{v:.3f}" for v in r[3:5]), *(f"{v:.1f}" for v in r[5:])] for r in rows)
with open(here / "groups.csv") as f:
    old = {(r[0], r[2]): [float(v) for v in r[3:8]] for r in list(csv.reader(f))[1:]}
seen = [(r, old[r[0], r[2]]) for r in rows if (r[0], r[2]) in old]
far = lambda cols: max((abs(r[3 + i] - o[i]), r[0], r[2]) for r, o in seen for i in cols)
print(len(seen), "rows shared with groups.csv; largest disagreement (groups.csv is rounded to .001 and .1)")
print("  bias left", far((0, 1)), "\n  percent", far((2,)), "\n  interval ends, points of percent", far((3, 4)))
print("  not in groups.csv:", sorted({r[0] for r in rows if (r[0], r[2]) not in old and "drawn" not in r[2]}))
for r in rows:
    if "drawn" in r[2] or r[0] == "All cortex measures":
        print(f"{r[2]} | {r[0]} ({r[1]}) | {r[3]:.3f} | {r[4]:.3f} | {r[5]:+.1f}% [{r[6]:+.1f}, {r[7]:+.1f}]")
