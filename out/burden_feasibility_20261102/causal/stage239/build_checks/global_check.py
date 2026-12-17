import sys
import numpy as np
from sklearn.neighbors import NearestNeighbors
C = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal"
sys.path[:0] = [C + "/stage239", C + "/stage108", C + "/stage107", C + "/stage221", C + "/..", "/home/ng24/projects/multiview-crl"]
import twonn239 as T

def prof(x, how):
    fit = x[:, :T.N_FIT]
    mu = fit.mean(1, keepdims=True)
    if how == "unit":
        sd = fit.std(1, keepdims=True); sd = np.where(sd > 0, sd, 1)
    else:
        sd = np.sqrt(((fit - mu) ** 2).sum(2).mean(1))[:, None, None]
    z = (x - mu) / sd
    m, e = (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
    r = np.trace(np.cov(e.T)) / np.trace(np.cov(m.T))
    dist, _ = NearestNeighbors(n_neighbors=65).fit(m).kneighbors(m)
    return r, T.gride(dist[:, 1:], 32)

for how in ("unit", "global"):
    print(f"== {how} scaling: measured r : GRIDE(32), per nominal ratio .005 .01 .02 .04 .08")
    for fam, cond in (("in", "uniform 0.75"), ("in", "gaussian 1.5"), ("out", 2.0)):
        for d in (1, 2, 3, 4, 8):
            if fam == "out" and d in (1, 3):
                continue
            cells = []
            for ratio in (0.005, 0.01, 0.02, 0.04, 0.08):
                vals = [prof(T.in_family(d, cond, ratio, [5, d, i, int(ratio * 1e4)]) if fam == "in" else
                             T.out_of_family(d, cond, ratio, [6, d, i, int(ratio * 1e4)]), how) for i in range(2)]
                cells.append(f"{np.mean([v[0] for v in vals]):.3f}:{np.mean([v[1] for v in vals]):4.1f}")
            print(f"  {fam} {str(cond):12s} D{d}: " + "  ".join(cells), flush=True)
