"""Made-up codes whose agreement along the trips looks like the real one: a wide range of T1-FLAIR correlations, many weak directions."""
import sys, time
import numpy as np
from types import SimpleNamespace
import align474 as M, other492 as B, score492 as X, score425 as S

N0, N1, NEW = 1121, 431, 1354
KNOWN = "known    272: N .641 NN .644 P .378 NP .483 | NP trips .540 .583 .627 .681 .742 .801 || new: N .673 NN .676 P .504 NP .585"

def codes(seed, c):
    r = np.random.default_rng([499, 2, seed])
    n = N0 + N1 + NEW
    ka, kb = c["ka"], c["kb"]
    fall = lambda k, p: np.arange(1, k + 1) ** -p / np.sqrt((np.arange(1, k + 1) ** (-2. * p)).sum())
    ra, rb = np.linspace(*c["ra"], ka), r.permutation(np.linspace(*c["rb"], kb))
    def pair(k, rho):
        g = r.standard_normal((n, k))
        return g, [np.sqrt(rho) * g + np.sqrt(1 - rho) * r.standard_normal((n, k)) for _ in range(2)]
    ga, a = pair(ka, ra); gb, b = pair(kb, rb)
    a, b = [x * fall(ka, c["pa"]) for x in a], [x * fall(kb, c["pb"]) for x in b]
    def code(wide, wa, wb, noise, g, sizes=None):
        la, lb = g.standard_normal((ka, wide)), g.standard_normal((kb, wide))
        return [(wa * a[v] @ la + wb * b[v] @ lb + noise * g.standard_normal((n, wide))) * (1 if sizes is None else sizes) for v in range(2)]
    out = {}
    for s in (42, 1):
        out["N", s] = code(292, 1, c["bN"], c["nN"], np.random.default_rng([seed, 1, s]), np.geomspace(1, .1, 292))
        out["P", s] = code(512, 1, c["bP"], c["nP"], np.random.default_rng([seed, 2, s]))
    return out

def blocks(got):
    b = {q: X.block(x, N0, q[0] == "N") for q, x in got.items()}
    return {"N": got["N", 42], "NN": X.joined(b["N", 42], b["N", 1]), "P": got["P", 42], "NP": X.joined(b["N", 42], b["P", 42])}

study = np.repeat(np.arange(4), (708, 351, 230, 65)); where = np.eye(4)[study]; folds = S.folds(study)
def agree_new(x, k=2):
    miss = []
    for fit, out in folds[:k]:
        w = [S.without(where, v, fit) for v in x]; w = [v / (v[fit].std(0) + 1e-12) for v in w]
        miss.append([B.crossed(w[1 - v], w[v], where, fit, out) for v in range(2)])
    return float(np.mean([1 - sum(m[v][0].sum() for m in miss) / sum(m[v][1].sum() for m in miss) for v in range(2)]))

def ratio(l):
    return float(np.mean([1 - sum(m[0, v, 0].sum() for m in l) / sum(m[0, v, 1].sum() for m in l) for v in range(2)]))

def agree_272(x, trips=(0,)):
    n = N0 + 272; tr = np.arange(N0); fold = np.random.default_rng(3).permutation(272) % 5
    z = [M.scaled(v[:n], tr) for v in x]; far = {t: [] for t in trips}
    for f in range(5):
        fit, out = N0 + np.flatnonzero(fold != f), N0 + np.flatnonzero(fold == f)
        s = M.Step(z, tr, fit) if len(trips) > 1 else None
        for t in trips:
            far[t].append(M.agreement(s.change("trip", t) if t else z, fit, out))
    return [ratio(far[t]) for t in trips]

T = (0, .1, .25, .5, 1, 2, 4)
def go(k, c):
    t0 = time.time(); x = blocks(codes(1, c)); f = lambda l: " ".join(f"{v:.3f}" for v in l)
    a = {q: agree_272(x[q])[0] for q in ("N", "NN", "P")}
    np_ = agree_272(x["NP"], T)
    new = {q: agree_new([v[N0 + N1:] for v in x[q]]) for q in x}
    return f"{k:8s} 272: N {a['N']:.3f} NN {a['NN']:.3f} P {a['P']:.3f} NP {np_[0]:.3f} | NP trips {f(np_[1:])} || new: " + " ".join(f"{q} {v:.3f}" for q, v in new.items()) + f"  {time.time() - t0:.0f} s"

if __name__ == "__main__":
    from joblib import Parallel, delayed
    base = dict(ka=60, kb=240, ra=(.97, .5), rb=(.95, .05), pa=.7, pb=.4, bN=.2, nN=.25, bP=1., nP=.3)
    C = {"base": {}, "rb low": dict(rb=(.9, 0)), "pb .2": dict(pb=.2), "kb 400": dict(kb=400, pb=.3), "noise": dict(nP=.6, nN=.4), "ra low": dict(ra=(.9, .3), bN=.1)}
    print(KNOWN)
    for s in Parallel(n_jobs=6, return_as="generator_unordered")(delayed(go)(k, base | v) for k, v in C.items()):
        print(s, flush=True)
