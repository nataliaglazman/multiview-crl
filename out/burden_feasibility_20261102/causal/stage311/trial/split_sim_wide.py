"""Can a four-part split of a 64-unit 1 mm code see fine detail that only one kind of model keeps?
Made-up codes only (no ADNI data). Stage 207's generator, widened to 64 units and four kinds of code:
C1 contrastive 1 mm, A1 autoencoder 1 mm, C2 contrastive 2 mm, A2 autoencoder 2 mm; three training runs each.
Split of one 1 mm code, in this order, read on new people:
  coarse  what the 2 mm codes (both models) predict of it
  both    what the other model's 1 mm runs add
  only    what the same model's other 1 mm runs add after that   <- the question
  rest    differs from run to run
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0, sys.argv[1])
import memorisation as M

if len(sys.argv) > 5 and sys.argv[5] == "wide":
    M.GAMMAS, M.ALPHAS = (0.0625, 0.25, 1.0), (0.03, 0.3, 3.0, 30.0)
SEEDS = (42, 1, 2)
KINDS = ("C1", "A1", "C2", "A2")
UNITS, EXTRA = 64, 4
NTR, NNEW = M.N_TRAIN, M.N_VAL + M.N_TEST
LAB = M.fold_labels(NTR)


def ss(r):
    return float(((r - r.mean(0)) ** 2).sum())


def predict(x, y, xn):
    """memorisation.shared_part (same grid, folds and choice), with one Cholesky per fit."""
    w = x.shape[1]
    d = np.maximum((x**2).sum(1)[:, None] + (x**2).sum(1)[None] - 2 * x @ x.T, 0)
    dn = np.maximum((xn**2).sum(1)[:, None] + (x**2).sum(1)[None] - 2 * xn @ x.T, 0)
    best = (np.inf,)
    for g in M.GAMMAS:
        k = np.exp(-g / w * d)
        for a in M.ALPHAS:
            oof = np.empty_like(y)
            for f in range(M.FOLDS):
                tr, te = np.flatnonzero(LAB != f), np.flatnonzero(LAB == f)
                mu = y[tr].mean(0)
                c = cho_factor(k[np.ix_(tr, tr)] + a * np.eye(len(tr)), lower=True, check_finite=False)
                oof[te] = k[np.ix_(te, tr)] @ cho_solve(c, y[tr] - mu, check_finite=False) + mu
            err = ((y - oof) ** 2).sum()
            if err < best[0]:
                best = (err, g, a, oof)
    _, g, a, oof = best
    mu = y.mean(0)
    c = cho_factor(np.exp(-g / w * d) + a * np.eye(len(y)), lower=True, check_finite=False)
    return oof, np.exp(-g / w * dn) @ cho_solve(c, y - mu, check_finite=False) + mu


def make(rng, shares, spread):
    """shares: planted content -> its share of the variance of the codes that hold it."""
    n = NTR + NNEW
    c = rng.standard_normal((n, 12))
    seen = c + 0.3 * rng.standard_normal(c.shape)
    held = {"fine_both": ("C1", "A1"), "fine_con": ("C1",), "fine_ae": ("A1",), "con": ("C1", "C2"), "ae": ("A1", "A2")}
    extra = {k: rng.standard_normal((n, EXTRA)) for k in held}
    extra = {k: v + 0.3 * rng.standard_normal(v.shape) for k, v in extra.items()}
    out = {}
    for kind in KINDS:
        for s in SEEDS:
            z = (seen @ M.mixing(rng, 12, UNITS) + 0.3 * M.harmonics(seen) @ M.mixing(rng, len(M.PAIRS), UNITS)
                 + spread * 0.6 * rng.standard_normal((n, 6)) @ M.mixing(rng, 6, UNITS)
                 + spread * 0.3 * rng.standard_normal((n, UNITS)))
            base = ss(z)
            for k, who in held.items():
                if kind in who and shares.get(k, 0) > 0:
                    t = extra[k] @ M.mixing(rng, EXTRA, UNITS)
                    z = z + np.sqrt(shares[k] / (1 - shares[k]) * base / ss(t)) * t
            out[kind, s] = M.standardized(z[:NTR], z[NTR:])
    return out


def split(codes, kind, seed):
    other = "A1" if kind == "C1" else "C1"
    rest = [s for s in SEEDS if s != seed]
    join = lambda pairs: tuple(np.hstack([codes[p][i] for p in pairs]) for i in (0, 1))
    steps = [join([(k, s) for k in ("C2", "A2") for s in rest]), join([(other, s) for s in rest]),
             join([(kind, s) for s in rest])]
    etr, enew = codes[kind, seed]
    total, parts = ss(enew), []
    for xtr, xnew in steps:
        qtr, qnew = predict(xtr, etr, xnew)
        parts.append((ss(enew) - ss(enew - qnew)) / total)
        etr, enew = etr - qtr, enew - qnew
    return parts + [1 - sum(parts)]


def one(job):
    name, shares, spread, seed = job
    codes = make(np.random.default_rng(seed), shares, spread)
    return name, {k: np.median([split(codes, k, s) for s in SEEDS], 0).tolist() for k in ("C1", "A1")}


if __name__ == "__main__":
    out, reps, spread = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    rest = {"fine_both": .05, "fine_ae": .05, "con": .05, "ae": .05}
    # a wider grid (argument 5 = wide): smoother kernels and stronger shrinkage, so weak signals are not thrown away
    cases = {"none": rest, "planted .02": {**rest, "fine_con": .02}, "planted .05": {**rest, "fine_con": .05}}
    if len(sys.argv) > 6:
        cases = {k: v for k, v in cases.items() if k in sys.argv[6].split(",")}
    t = time.time()
    jobs = [(n, sh, spread, 1000 * i + j) for i, (n, sh) in enumerate(cases.items()) for j in range(reps)]
    with Pool(8) as p:
        rows = p.map(one, jobs, chunksize=1)
    print(f"spread {spread}, {reps} datasets a case, {time.time() - t:.0f} s")
    for n in cases:
        for k in ("C1", "A1"):
            v = np.array([r[k] for m, r in rows if m == n])
            print(f"{n:12s} {k}: coarse {v[:,0].mean():.3f}  both {v[:,1].mean():.3f}  only {v[:,2].mean():.3f} "
                  f"[{v[:,2].min():.3f}, {v[:,2].max():.3f}]  rest {v[:,3].mean():.3f}")
    json.dump(rows, open(out, "w"))
