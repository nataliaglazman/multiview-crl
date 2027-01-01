"""Independently check the reported point estimates against the group arrays."""

import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
linear, bias, kernel, matched = [np.load(root / f"{a}.npz") for a in ("linear", "bias", "nonlinear", "matched")]
old = np.load(root.parent / "stage462/back/groups.npz")
labels = ["Contrastive", "Local only", "Autoencoder"]
fields = [
    "distance",
    "shared",
    "individual",
    "linear_whole",
    "linear_independent",
    "linear_faint",
    "variance_left",
]
terms = ["whole", "independent", "faint"]
with (root / "sweep.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 72
n = 0
for a in rows:
    k, arm, task, i = int(a["k"]), a["removal"], a["task"], labels.index(a["model"])
    main = 1 if task == "motion" else 8

    def verify(name, variable):
        global n
        assert abs(float(a[name]) - np.mean(variable)) < 1e-10, (name, a, variable)
        n += 1

    for j, name in enumerate(fields + ["bias"]):
        if arm == "matched":
            if name != "bias":
                verify(name, matched[task][i, :, :, j])
        else:
            v = bias[task + "_" + arm][i] if name == "bias" else linear[task + "_" + arm][i, ..., j]
            if arm == "random":
                verify(name, v[:, :, k.bit_length() - 1])
            elif arm == "intact":
                verify(name, v[:, 0])
            else:
                verify(name, v[:, k.bit_length() - 1, 0])
    for j, name in enumerate(terms):
        if arm == "intact":
            key = ("whole|all", "own|all", "own|faint")[j]
            ref = old["okj"[i] + "|side|" + key][:, 0]
            assert abs(float(a[name]) - np.mean(ref)) < 1e-7
            verify(name, kernel["intact"][i, :, 0, 0, j])
        elif arm == "learned":
            if k == main:
                verify(name, kernel[task + "_main"][i, :, 0, 0, j])
            else:
                col = sorted({1, 2, 4, 8, 16} - {main}).index(k)
                verify(name, kernel[task + "_other"][i, :, col, 0, j])
        elif arm == "random" and k == main:
            verify(name, kernel[task + "_random"][i, :, :, 0, j])
        else:
            assert a[name] == ""
with (root / "controls.csv").open() as f:
    checks = [r for r in csv.DictReader(f) if r["metric"] in ("individual", "shared", "distance")]
assert len(checks) == 36 and all(
    r["learned_lower_than"] == "32" and r["learned_lower_seed_pairs"] == "3" for r in checks
)
print(f"Verified {n} point estimates and {len(checks)} random-control comparisons.")
