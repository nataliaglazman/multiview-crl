import sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln
from sklearn.neighbors import NearestNeighbors
C = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal"
sys.path[:0] = [C + "/stage239", C + "/stage108", C + "/stage107", C + "/stage221", C + "/..", "/home/ng24/projects/multiview-crl"]
import twonn239 as T
import width_estimators as WE

def gride(dist, n1):
    """Denti et al. 2022: MLE of d from mu = r_{2 n1} / r_{n1} over all points."""
    n2 = 2 * n1
    lmu = np.log(np.maximum(dist[:, n2 - 1], 1e-12) / np.maximum(dist[:, n1 - 1], 1e-12))
    lmu = lmu[lmu > 0]
    def nll(d):
        a = d * lmu
        return -(len(lmu) * np.log(d) + (n2 - n1 - 1) * (a + np.log(-np.expm1(-a))).sum() - ((n2 - 1) * d + 1) * lmu.sum()
                 - len(lmu) * betaln(n2 - n1, n1))
    return minimize_scalar(nll, bounds=(0.05, 80), method="bounded").x

def profile(x):
    fit, read = WE.standardize(x[:, :T.N_FIT], x[:, T.N_FIT:])
    both = np.concatenate([fit, read], axis=1)
    m, e = (both[0] + both[1]) / 2, (both[0] - both[1]) / 2
    r = np.trace(np.cov(e.T)) / np.trace(np.cov(m.T))
    dist, _ = NearestNeighbors(n_neighbors=129).fit(m).kneighbors(m)
    return r, [gride(dist[:, 1:], n1) for n1 in (1, 2, 4, 8, 16, 32, 64)]

print("scales n1 = 1 2 4 8 16 32 64 (n1 = 1 is TwoNN)")
for fam in ("in", "out"):
    for ratio in (0.01, 0.04, 0.1):
        for k in (2, 4, 8, 16):
            rows = []
            for i in range(2):
                x = T.in_family(k, "uniform 1.5", ratio, [7, k, i, int(ratio * 1000)]) if fam == "in" else \
                    T.out_of_family(k, 2.0, ratio, [8, k, i, int(ratio * 1000)])
                rows.append(profile(x))
            r = np.mean([a for a, _ in rows])
            prof = np.mean([b for _, b in rows], axis=0)
            print(f"{fam:3s} nominal {ratio:.2f} (measured {r:.3f}) k {k:2d}: " + " ".join(f"{v:5.1f}" for v in prof), flush=True)
