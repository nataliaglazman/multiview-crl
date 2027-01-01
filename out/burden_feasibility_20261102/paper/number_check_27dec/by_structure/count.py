"""Bias left by brain structure, both adjustments, five comparisons. Group-level output only.
   python -I -B count.py PARTS_371 PARTS_382 OUT.csv      (see README.md)"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

study = Path(__file__).resolve().parents[3]
names = [m["name"] for m in json.loads((study / "causal/stage371/measures371.json").read_text())["measures"]]
G = {"Fourth ventricle": ["ST9SV"], "Third ventricle": ["ST127SV"], "Lateral ventricles": ["ST37SV", "ST96SV"], "Temporal horns": ["ST30SV", "ST89SV"]}
G["All six ventricle measures"] = sum(G.values(), [])
G["Hippocampus"] = ["ST29SV", "ST88SV"]
G["Amygdala"] = ["ST12SV", "ST71SV"]
G["Deep grey matter"] = ["ST61SV", "ST120SV", "ST16SV", "ST75SV", "ST53SV", "ST112SV", "ST42SV", "ST101SV"]
used = set(sum(G.values(), []))
G["Other inner measures"] = [m for m in names if m.endswith("SV") and m not in used]
G["Cortex"] = [m for m in names if not m.endswith("SV")]
assert [len(v) for v in G.values()] == [1, 1, 2, 2, 6, 2, 2, 8, 30, 205]
COMPARE = [("16 regions, 1 mm", 1, "F16", "Ap", True), ("Whole brain, 1 mm", 1, "R1e", "P1e", False), ("Whole brain, 2 mm", 1, "Se", "Qe", False),
           ("Whole brain, 2 mm, tuned autoencoder", 1, "Se", "T40", False), ("Scans with drawn spots, whole brain, 2 mm", 2, "C", "R", False)]
WAYS = (("gentler", "a tenth"), ("usual", "as now"))
runs = np.random.default_rng(344).integers(0, 3, (1000, 3))


def load(folder, code, way):
    out = {}
    for i in range(18):
        with np.load(Path(folder) / f"bias_{code}_side_{i}.npz") as z:
            block = z["bias"][:, z["ways"].astype(str).tolist().index(way)]
            out |= {n: block[..., j] for j, n in enumerate(z["names"].astype(str))}
    assert sorted(out) == sorted(names)
    return out


def line(x, one):
    """Middle of three runs: the value, then 1,000 draws of people and runs. One run: people only (seed 42 is run 0)."""
    return x[0] if one else np.concatenate([[np.median(x[:, 0])], [np.median(x[r, d + 1]) for d, r in enumerate(runs)]])


with open(sys.argv[3], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("adjustment,comparison,group,measures,bias contrastive,bias autoencoder,gap,gap low,gap high,less bias %,low,high".split(","))
    for label, way in WAYS:
        for name, k, a, b, one in COMPARE:
            A, B = load(sys.argv[k], a, way), load(sys.argv[k], b, way)
            for g, ms in G.items():
                x, z = (line(np.mean([D[m] for m in ms], 0), one) for D in (A, B))
                gap, less = z - x, 100 * (z - x) / z
                ends = lambda v: np.quantile(v[1:], (0.025, 0.975))
                w.writerow([label, name, g, len(ms), *(f"{v:.5f}" for v in (x[0], z[0], gap[0], *ends(gap))), *(f"{v:.3f}" for v in (less[0], *ends(less)))])
