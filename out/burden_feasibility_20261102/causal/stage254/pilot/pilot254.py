"""Pilot for the new stage's rules, made-up data only. One chain, n = 1,014. Blocks of 64: the box (carries the target),
the whole brain (carries a little), three extra blocks for P and three for Y. World null: every extra block is noise.
World plant: P's middle block also carries a second latent of the target, Y's extra blocks do not.
Reader: one RBF kernel per block (PCA-like scale), weights (box, whole, extra) on the simplex in steps of .25, the extra
weight split evenly over the three blocks; gamma, alpha and weights chosen on the inner folds per column."""
import sys, numpy as np
from joblib import Parallel, delayed
import reader_sim as S
GAM = (3e-4, 1e-3, 3e-3, 1e-2)
W = [(b/4, w/4, (4-b-w)/4) for b in range(5) for w in range(5-b)]
N = 1014
def block(rng, lat=None, s=.8):
    f = rng.standard_normal((N, 64))
    if lat is not None: f += s * lat @ rng.standard_normal((lat.shape[1], 64))
    f *= np.arange(1, 65) ** -.25
    return f / np.sqrt(f.var(0).mean())
def one(seed, plant):
    rng = np.random.default_rng([254, seed, int(plant > 0)])
    L, M = rng.standard_normal((N, 4)), rng.standard_normal((N, 4))
    y = .4 * L + plant * M + rng.standard_normal((N, 4)); t = (y - y.mean(0)) / y.std(0)
    box, whole = block(rng, L), block(rng)
    ex = {"P": [block(rng), block(rng, M if plant else None), block(rng)], "Y": [block(rng) for _ in range(3)]}
    D = {"b": S.sq(box), "w": S.sq(whole), **{a: [S.sq(e) for e in v] for a, v in ex.items()}}
    K = {}
    for g in GAM:
        kb, kw = np.exp(-g * D["b"]), np.exp(-g * D["w"]); ke = {a: sum(np.exp(-g * d) for d in D[a]) / 3 for a in ex}
        for w in W:
            if w[2] == 0: K[("X", w, g)] = w[0] * kb + w[1] * kw
            else:
                for a in ex: K[(a, w, g)] = w[0] * kb + w[1] * kw + w[2] * ke[a]
    x = [k for k in K if k[0] == "X"]
    o = S.read(K, t, {"B": ([k for k in x if k[1][0] == 1], S.A_ALL), "X": (x, S.A_ALL),
                      "P": (x + [k for k in K if k[0] == "P"], S.A_ALL), "Y": (x + [k for k in K if k[0] == "Y"], S.A_ALL)})
    r = {a: S.r2(t, o[a][0]).mean() for a in o}
    boot = np.random.default_rng([254, 1, seed]); iv = {}
    for a, b in (("P", "X"), ("P", "Y"), ("X", "B")):
        d = []
        for _ in range(500):
            i = boot.integers(0, N, N); d.append(S.r2(t[i], o[a][0][i]).mean() - S.r2(t[i], o[b][0][i]).mean())
        iv[(a, b)] = (r[a] - r[b], *np.percentile(d, [2.5, 97.5]))
    edge = np.mean([al == 100.0 for _, al in o["P"][2]])
    return r, iv, edge
if __name__ == "__main__":
    jobs = [(s, p) for p in (0.0, .22) for s in range(int(sys.argv[1]))]
    R = Parallel(int(sys.argv[2]))(delayed(one)(*j) for j in jobs)
    for p in (0.0, .22):
        q = [r for r, j in zip(R, jobs) if j[1] == p]
        print("planted" if p else "null", "reads", {a: round(float(np.mean([x[0][a] for x in q])), 3) for a in "BXPY"}, "alpha at 100:", round(float(np.mean([x[2] for x in q])), 2))
        for k in (("P", "X"), ("P", "Y"), ("X", "B")):
            a = np.array([x[1][k] for x in q])
            print(f"  {k[0]}-{k[1]}: mean {a[:,0].mean():+.3f} sd {a[:,0].std():.3f}; interval width {np.median(a[:,2]-a[:,1]):.3f}; called gain at .02: {np.mean((a[:,0]>=.02)&(a[:,1]>0)):.2f}; upper end under .02: {np.mean(a[:,2]<.02):.2f}")
