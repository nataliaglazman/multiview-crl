"""Stage 367, second route; shares no code with one367.py. python recount367.py PARTS_FOLDER REPORT.json"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

parts, rep = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
d = np.load(parts / "b_s42.npz")
x, y, held = d["x"].astype(np.float64), d["y"], d["held"]
x = x[:, x[~held].std(0) > 1e-6]
scale = StandardScaler().fit(x[~held])
a, b = scale.transform(x[~held]), scale.transform(x[held])
t = pickle.loads((parts / "t_s42.pkl").read_bytes())["b"]
problems = [] if a.shape[1] == t["columns"] else [f"{a.shape[1]} columns, not {t['columns']}"]
mine = np.array([r2_score(y[held, j], Ridge(alpha=s * a.shape[1], solver="cholesky").fit(a, y[~held, j]).predict(b)) for j, s in enumerate(t["strength"]["all"])])
got = [rep["check 1"]["ways"]["all"]["scores"]["b"][k]["copies"][0] for k in ("main", "whole hippocampus")]
for name, u, v in zip(("main score", "whole hippocampus"), (mine[:6].mean(), mine[6:].mean()), got):
    print(f"map b, seed 42, {name}: {u:.6f} here, {v:.6f} there")
    problems += [name] * (abs(u - v) > 1e-3)
# the strength for one measure, leaving people out one at a time
k, j, grid = a @ a.T / a.shape[1], 0, np.logspace(-5, 6, 23)
err, n = np.zeros(len(grid)), len(k)
for i in range(n):
    keep = np.arange(n) != i
    m = k[np.ix_(keep, keep)]
    row, col = m.mean(0), k[i, keep]
    lam, vec = np.linalg.eigh(m - row - row[:, None] + m.mean())
    mean = y[~held, j][keep].mean()
    proj = vec.T @ (y[~held, j][keep] - mean)
    side = vec.T @ (col - row - col.mean() + m.mean())
    err += [(y[~held, j][i] - mean - (side * proj / (np.maximum(lam, 0) + g)).sum()) ** 2 for g in grid]
print(f"strength for the left hippocampus: {grid[err.argmin()]:.4g} here, {t['strength']['all'][j]:.4g} there")
problems += ["strength"] * (not np.isclose(grid[err.argmin()], t["strength"]["all"][j]))
# check 2's comparison C with other draws, person by person
p, rng = pickle.loads((parts / "theirs.pkl").read_bytes()), np.random.default_rng(1)
score = lambda s, i: np.mean([1 - ((y[held][i, c] - s[held][i, c]) ** 2).sum() / ((y[held][i, c] - y[held][i, c].mean()) ** 2).sum() for c in range(6)])
gap = lambda i: np.mean([score(p[f"pair_s{s}", 0], i) - score(p[f"pair2mm_s{s}", 0], i) for s in (42, 1, 2)])
boot = [gap(rng.integers(0, held.sum(), held.sum())) for _ in range(4000)]
c = rep["check 2"]["stage 330's reader"]["C"]
print(f"comparison C: {gap(np.arange(held.sum())):+.5f}, standard error {np.std(boot):.5f} here; {c['point']:+.5f}, {c['se']:.5f} there")
problems += ["C"] * (abs(gap(np.arange(held.sum())) - c["point"]) > 1e-9 or abs(np.std(boot) / c["se"] - 1) > .06)
print("RECOUNT", "PASSES" if not problems else f"FAILS: {problems}")
sys.exit(bool(problems))
