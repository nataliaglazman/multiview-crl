"""Stage 325: a second PC, written apart from causal-learn, on the graphs of pcregions325.py; and its wide tests against plain regressions on made-up rows
with exactly these correlations.   python checkpc325.py codes.json one | tests | all"""
import json, sys
from itertools import combinations
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import chi2, f as F
import pcregions325 as P
from pc325 import Saved

def plain_pc(test, nodes, cutoff, most=99):
    near, d = {a: set(range(nodes)) - {a} for a in range(nodes)}, 0
    while d <= most and any(len(v) - 1 >= d for v in near.values()):
        then = {a: frozenset(v) for a, v in near.items()}
        for a, b in combinations(range(nodes), 2):
            if b in then[a] and any(test(a, b, s) > cutoff for side in (then[a] - {b}, then[b] - {a}) for s in combinations(sorted(side), d)):
                near[a].discard(b); near[b].discard(a)
        d += 1
    return np.array([[j in near[i] for j in range(nodes)] for i in range(nodes)])

def one(c, tested, n, m, g):
    net = P.tables(c, n, np.arange(11 + g * 10, 21 + g * 10), tested, m)
    return all(np.array_equal(plain_pc(Saved(net), 9, q), P.pc_links(Saved(net), 9, q)) for q in P.CUTOFFS)

def whole(c, tested, n, m, q):
    return np.array_equal(plain_pc(P.Blocks(c, n, tested, m), 24, q, P.MOST), P.pc_links(P.Blocks(c, n, tested, m), 24, q, P.MOST))

codes = json.load(open(sys.argv[1])); n, m = codes["counts"]["all"], codes["counts"]["tested"]
nets = [(P.square(t["all"]), P.square(t["tested"])) for v in ("T1", "FLAIR") for t in codes[v]]
if sys.argv[2] in ("one", "tests"):
    if sys.argv[2] == "one":
        same = Parallel(n_jobs=4)(delayed(one)(*t, n, m, g) for t in nets for g in range(16)); print("one region at a time: the second PC gives the same graph in", sum(same), "of", len(same), "(both cutoffs)")
    # rows with exactly these correlations: every test as a plain regression on them
    c, tested = nets[0]; rng = np.random.default_rng(0); worst = 0
    z = rng.standard_normal((n, len(c))); z -= z.mean(0); u = np.linalg.qr(z)[0]; x = u @ np.linalg.cholesky(c).T
    b = P.Blocks(c, n, tested, m); left = lambda y, z: y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    for _ in range(300):
        k = rng.integers(0, 4); picked = rng.choice(23, 2 + k, replace=False); a, d, s = picked[0], picked[1], picked[2:]
        given = np.column_stack([np.ones(n), x[:, 7:11], *(x[:, b.at[j]] for j in s)]); A, D = left(x[:, b.at[a]], given), left(x[:, b.at[d]], given)
        if A.shape[1] == D.shape[1] == 10:
            E = left(D, A); log = np.linalg.slogdet(E.T @ E)[1] - np.linalg.slogdet(D.T @ D)[1]; p = chi2.sf(-(n - given.shape[1] - 10.5) * log, 100)
        elif A.shape[1] == D.shape[1] == 1:
            r = (A * D).sum() / np.sqrt((A**2).sum() * (D**2).sum()); p = chi2.sf(-(n - given.shape[1] - 1.5) * np.log(1 - r * r), 1)
        else:
            A, D = (A, D) if A.shape[1] == 10 else (D, A); E = left(D, A); free = n - given.shape[1] - 10; p = F.sf(((D**2).sum() - (E**2).sum()) / 10 / ((E**2).sum() / free), 10, free)
        q = b(a, d, tuple(s))
        if max(p, q) > 1e-200: worst = max(worst, abs(np.log10(max(p, 1e-300) / max(q, 1e-300))))
    print("300 random tests of the graph with all regions against plain regressions: largest difference in log10 p", f"{worst:.1e}")
else:
    same = Parallel(n_jobs=3)(delayed(whole)(*nets[i], n, m, q) for i, q in ((0, .01), (3, .01), (1, .05))); print("all regions in one graph: the second PC gives the same graph in", sum(same), "of", len(same))
