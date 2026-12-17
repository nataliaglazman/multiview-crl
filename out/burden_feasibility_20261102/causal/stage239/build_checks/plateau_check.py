import sys
import numpy as np
from sklearn.neighbors import NearestNeighbors
C = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal"
sys.path[:0] = [C + "/stage239", C + "/stage108", C + "/stage107", C + "/stage221", C + "/..", "/home/ng24/projects/multiview-crl"]
import twonn239 as T
SC = (1, 4, 16, 32, 64, 128, 256)

def prof(x):
    fit = x[:, :T.N_FIT]
    mu = fit.mean(1, keepdims=True)
    sd = np.sqrt(((fit - mu) ** 2).sum(2).mean(1))[:, None, None]
    z = (x - mu) / sd
    m, e = (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
    dist, _ = NearestNeighbors(n_neighbors=2 * SC[-1] + 1).fit(m).kneighbors(m)
    return [T.gride(dist[:, 1:], s) for s in SC]

print("GRIDE at n1 =", SC, "(global scaling)")
for ratio in (0.01, 0.04, 0.1):
    for fam, cond in (("in", "uniform 0.75"), ("in", "gaussian 1.5"), ("out", 2.0), ("out", 4.0)):
        for d in (1, 2, 4, 8):
            p = np.mean([prof(T.in_family(d, cond, ratio, [9, d, i, int(ratio * 1e4)]) if fam == "in" else
                              T.out_of_family(d, cond, ratio, [10, d, i, int(ratio * 1e4)])) for i in range(2)], axis=0)
            print(f"r {ratio:.2f} {fam} {str(cond):12s} k {d}: " + " ".join(f"{v:5.1f}" for v in p), flush=True)
