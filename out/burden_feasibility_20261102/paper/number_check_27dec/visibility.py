"""How visible a measure must be before half of such measures are read (R2 of .10 or more). Read only, group results.
Run from the causal/ folder: python ../paper/number_check_27dec/visibility.py
The curve fit is stage304/quick/after/fig4_both.py's own. Visibility = what the scan's 64 patterns read."""
import csv
import json

import numpy as np


def load(p):
    return json.load(open(p))


src = open("stage304/quick/after/fig4_both.py").read()
ns = {}
exec(src[src.index("def fit") : src.index("fam = {}")], {"np": np}, ns)
fit = ns["fit"]
o, r = load("stage304/quick/out/result.json"), load("stage314/out/result.json")
assert r["names"] == o["whole"]["names"] == o["own"]["names"]


def at(x, y, i):
    return fit(x[i], (y[i] >= 0.1).astype(float))


def half(x, R, A, label):
    a, rng, d = np.arange(len(x)), np.random.default_rng(0), []
    for _ in range(400):
        i = rng.integers(0, len(x), len(x))
        d.append(at(x, A, i) - at(x, R, i))
    lo, hi = np.percentile(d, [2.5, 97.5])
    c, e = at(x, R, a), at(x, A, a)
    print(f"{label}: contrastive {c:.4f}, autoencoder {e:.4f}, difference {e - c:+.4f} [{lo:+.4f}, {hi:+.4f}]; read {(R >= 0.1).sum()} and {(A >= 0.1).sum()} of {len(x)}")


def reads(how, k):
    return np.concatenate([o[t][how][k] for t in ("whole", "own")])


half(reads("one", "image"), reads("one", "R"), reads("one", "A"), "one scan, 512 units")
half(reads("both", "image"), reads("both", "R"), reads("both", "A"), "both scans side by side, 512 units")
for w in ("512", "256", "128", "64"):
    R, A = [np.concatenate([r["leads"][w][t][k] for t in ("whole", "own")]) for k in "xy"]
    assert abs(R[:253].mean() - r["cells"]["R" if w == "512" else "R" + w]["best"]["all 253"][0]) < 1e-9
    half(reads("both", "image"), R, A, f"both scans, way picked in the training folds, {w} units")
rows = [q for q in csv.DictReader(open("stage281/features.csv")) if q["family"].startswith("FreeSurfer")]
x, y = [np.array([float(q[k]) for q in rows]) for k in ("image", "twin")]
rng = np.random.default_rng(0)
lo, hi = np.percentile([at(x, y, rng.integers(0, len(x), len(x))) for _ in range(400)], [2.5, 97.5])
print(f"one scan, untrained copy of the autoencoder: {at(x, y, np.arange(len(x))):.4f} [{lo:.4f}, {hi:.4f}]; read {(y >= 0.1).sum()} of {len(x)}")
