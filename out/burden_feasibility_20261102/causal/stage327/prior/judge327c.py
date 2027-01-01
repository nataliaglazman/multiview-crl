"""Stage 327, before its rules: ways to ask "in particular?" on toy327c.py's worlds.   python judge327c.py FILE.npz ...
  at the stops  what changes, F minus S                           equal L  the same where S reads what lasts equally well
  matched       the extra loss of what changes beside what lasts at the same strength (curves327.matched)
  C             the change slope at the stops                     C, equal L
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import curves327 as Q
def ways(r2, c, stops, lost):  # r2 arm x seed x checkpoint x feature x draws; c the same without features
    k = lost > lost.min(); L, K = r2[:, :, :, ~k].mean(3), r2[:, :, :, k].mean(3); span, kinds = lost.max() - lost.min(), np.zeros(len(lost)); at = lambda x, a, i: Q.near(x[a, i], stops[a][i])
    stop = lambda x: lambda a, i, b, j: at(x, b, j) - at(x, a, i); same = lambda x: lambda a, i, b, j: Q.same_level(L[a, i], x[a, i], stops[a][i], L[b, j], x[b, j], stops[b][j])
    return {"at the stops": stop(K), "equal L": same(K), "matched": lambda a, i, b, j: Q.matched(at(r2, b, j).T, at(r2, a, i).T, lost, kinds, span), "C": stop(c), "C, equal L": same(c), "L": stop(L)}
if __name__ == "__main__":
    for path in sys.argv[1:]:
        z = np.load(path); n = len(z["r2"]); stops = z["stops"]; print(f"{Path(path).stem}: {n} worlds; stops S {np.median(stops[:, 0]):.0f}, F {np.median(stops[:, 1]):.0f} of {z['r2'].shape[3]} checkpoints"); R = {}
        for w in range(n):
            for name, gap in ways(z["r2"][w].astype(float), z["c"][w].astype(float), stops[w], z["lost"]).items(): R.setdefault(name, []).append(Q.compare(gap, 3, stops[w]))
        for name, d in R.items():
            p, hi, lo = (np.array([x[k] for x in d]) for k in ("point", "hi", "lo")); print(f"   {name:12s} {p.mean():+.4f} (error over worlds {p.std(ddof=1) / n**.5:.4f}); standard error {np.mean(hi - lo) / 4:.4f}; below 0 in {np.sum(hi < 0)} of {n}, above 0 in {np.sum(lo > 0)}")
