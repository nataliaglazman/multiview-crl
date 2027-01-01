"""Does what is left of a region's code, after the other regions' prediction is removed, still read that region's own measures? Rules in RULES.md.

analyse(codes, y): codes is a list of runs, each people x regions x units; y is people x measures.
  python own_region.py toy OUT.json [--tries 20] [--people 431]
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np

LAMS = np.logspace(-3, 3, 13)
READ, KEPT, LOSS, NULL = 0.10, 0.25, 0.02, 0.02


def scale(train, test):
    m, s = train.mean(0), train.std(0)
    s = np.where(s > 1e-9, s, 1)
    return (train - m) / s, (test - m) / s


def ridge(x, y, tests):
    """Ridge with one penalty per target, picked by leave-one-out. Returns the predictions for each of tests and the leave-one-out R2."""
    mx, m = x.mean(0), y.mean(0)
    x = x - mx
    k = x @ x.T / x.shape[1]
    w, q = np.linalg.eigh(k)
    w, z = np.maximum(w, 0), q.T @ (y - m)
    n, err = len(x), []
    for lam in LAMS:
        g = 1 / (w + lam * w.mean())
        err.append(((q @ (g[:, None] * z)) / ((q**2) @ g - 1 / (n * lam * w.mean()))[:, None]) ** 2)  # the last term is the intercept's share
    err = np.stack([e.sum(0) for e in err])
    best = err.argmin(0)
    g = 1 / (w[:, None] + LAMS[best] * w.mean())
    dual = q @ (g * z)
    base = ((y - m) ** 2).sum(0) * (n / (n - 1)) ** 2
    return [(t - mx) @ (x.T @ dual) / x.shape[1] + m for t in tests], 1 - err.min(0) / base


def folds(n, k, rng):
    return np.array_split(rng.permutation(n), k)


def flat(x, keep):
    return x[:, keep].reshape(len(x), -1)


def leftovers(x, t, rng):
    """Every region minus the other regions' prediction; for the fitting people that prediction is out of fold too."""
    n, r = x.shape[:2]
    a, b = np.empty_like(x), np.empty_like(t)
    parts = folds(n, 5, rng)
    for i in range(r):
        rest = [j for j in range(r) if j != i]
        b[:, i] = t[:, i] - ridge(flat(x, rest), x[:, i], [flat(t, rest)])[0][0]
        for p in parts:
            f = np.setdiff1d(np.arange(n), p)
            a[p, i] = x[p, i] - ridge(flat(x[f], rest), x[f, i], [flat(x[p], rest)])[0][0]
    return a, b


def one_run(x, y, seed):
    """Out-of-fold predictions of every measure, and each fold's choice of own region."""
    rng, (n, r), m = np.random.default_rng(seed), x.shape[:2], y.shape[1]
    out = {"all": np.empty((n, m)), "block": np.empty((n, m)), "left": np.empty((n, r, m)), "drop": np.empty((n, r, m)), "own": np.empty((n, m), int)}
    for p in folds(n, 5, rng):
        f = np.setdiff1d(np.arange(n), p)
        a, b = scale(x[f].reshape(len(f), -1), x[p].reshape(len(p), -1))
        a, b = a.reshape(len(f), *x.shape[1:]), b.reshape(len(p), *x.shape[1:])
        out["all"][p] = ridge(flat(a, slice(None)), y[f], [flat(b, slice(None))])[0][0]
        la, lb = leftovers(a, b, rng)
        blocks, inner = [], []
        for i in range(r):
            rest = [j for j in range(r) if j != i]
            (g,), score = ridge(a[:, i], y[f], [b[:, i]])
            blocks.append(g)
            inner.append(score)
            out["drop"][p, i] = ridge(flat(a, rest), y[f], [flat(b, rest)])[0][0]
            s, t = scale(la[:, i], lb[:, i])
            out["left"][p, i] = ridge(s, y[f], [t])[0][0]
        own = np.argmax(inner, 0)
        out["own"][p] = own
        out["block"][p] = np.stack(blocks)[own, :, np.arange(m)].T
    return out


def errors(o, y):
    """Squared errors, people x measures, for the four reads the rules use; the other regions' reads are averaged over regions as errors."""
    r, take = o["left"].shape[1], lambda v: np.take_along_axis(v, o["own"][:, None], 1)[:, 0]
    e = {k: (o[k] - y[:, None] if o[k].ndim == 3 else o[k] - y) ** 2 for k in ("all", "block", "left", "drop")}
    other = lambda v: (v.sum(1) - take(v)) / (r - 1)
    return {"all": e["all"], "block": e["block"], "left own": take(e["left"]), "left other": other(e["left"]), "drop own": take(e["drop"]), "drop other": other(e["drop"])}


def read(errs, y, idx, keep=None):
    """R2 of each read, averaged over runs, then K and L over the measures in keep. errs is the runs' mean errors."""
    c = np.bincount(idx, minlength=len(y)).astype(float)
    var = c @ y**2 - (c @ y) ** 2 / len(idx)
    r2 = {k: 1 - c @ e / var for k, e in errs.items()}
    keep = r2["all"] >= READ if keep is None else keep
    if not keep.any():
        return None, None, keep, r2
    kept = (r2["left own"] - r2["left other"])[keep].mean() / max(r2["block"][keep].mean(), 1e-9)
    return float(kept), float((r2["drop other"] - r2["drop own"])[keep].mean()), keep, r2


def verdict(k, l):
    if k[0] >= KEPT and l[0] >= LOSS and k[1] > 0 and l[1] > 0:
        return "promising"
    return "probably not worth training" if k[2] < KEPT or l[2] < LOSS else "unclear"


def analyse(codes, y, seed=0, draws=1000):
    y = (y - y.mean(0)) / y.std(0)
    return combine([one_run(np.asarray(x, float), y, seed) for x in codes], y, seed, draws)


def combine(runs, y, seed=0, draws=1000):
    """The verdict from every run's predictions; y is standardized."""
    n, errs = len(y), [errors(o, y) for o in runs]
    errs = {k: np.mean([e[k] for e in errs], 0) for k in errs[0]}
    k, l, keep, r2 = read(errs, y, np.arange(n))
    if k is None:
        return {"word": "nothing is read", "measures": 0}
    rng = np.random.default_rng(seed + 1)
    boot = np.array([read(errs, y, rng.integers(0, n, n), keep)[:2] for _ in range(draws)])
    ends = lambda v, b: [v, *np.percentile(b, [2.5, 97.5]).tolist()]
    kk, ll = ends(k, boot[:, 0]), ends(l, boot[:, 1])
    return {"word": verdict(kk, ll), "K": kk, "L": ll, "measures": int(keep.sum()), "r2": {a: float(v[keep].mean()) for a, v in r2.items()},
            "per measure": {a: v.tolist() for a, v in r2.items()}, "own": [[np.bincount(o["own"][:, j], minlength=o["left"].shape[1]).tolist() for j in range(y.shape[1])] for o in runs]}


def shuffled(codes, y, seed=0):
    """The gate: mean R2 of all regions with people shuffled."""
    y = (y - y.mean(0)) / y.std(0)
    order, got = np.random.default_rng(seed + 9).permutation(len(y)), []
    for x in codes:
        x, pred = np.asarray(x, float)[order], np.empty_like(y)
        for p in folds(len(y), 5, np.random.default_rng(seed)):
            f = np.setdiff1d(np.arange(len(y)), p)
            a, b = scale(x[f].reshape(len(f), -1), x[p].reshape(len(p), -1))
            pred[p] = ridge(a, y[f], [b])[0][0]
        got.append(1 - ((pred - y) ** 2).sum(0) / (y**2).sum(0))
    return float(np.mean(got))


# --- made-up data ----------------------------------------------------------------------------------------------------


def world(kind, n, seed, regions=16, units=32, runs=3, measures=84):
    """shared: six whole-brain factors in every region. uneven: the same, clearer in some regions. own: plus three factors only that region holds. faint: the same, a smaller part of the measures (described, no gate)."""
    rng = np.random.default_rng(seed)
    g, own = rng.standard_normal((n, 6)), rng.standard_normal((n, regions, 3))
    noise = np.full(regions, 0.7) if kind != "uneven" else rng.uniform(0.3, 1.5, regions)
    codes = []
    for _ in range(runs):
        x = np.empty((n, regions, 2 * units))
        for i in range(regions):
            for v in range(2):
                f = np.c_[g, own[:, i]] if kind in ("own", "faint") else g
                h = np.tanh(f @ rng.standard_normal((f.shape[1], units)) / 2)
                x[:, i, v * units : (v + 1) * units] = h + noise[i] * rng.standard_normal((n, units))
        codes.append(x)
    y = np.empty((n, measures))
    for j in range(measures):
        a, b = rng.standard_normal(6), rng.standard_normal(3)
        s = g @ a / np.linalg.norm(a)
        if kind in ("own", "faint"):
            part = {"own": 0.5, "faint": 0.2}[kind]
            s = np.sqrt(1 - part) * s + np.sqrt(part) * own[:, j % regions] @ b / np.linalg.norm(b)
        y[:, j] = np.sqrt(0.4) * s + np.sqrt(0.6) * rng.standard_normal(n)
    return codes, y


def attempt(job):
    kind, t, people, draws = job
    codes, y = world(kind, people, 1000 + t)
    d = analyse(codes, y, t, draws)
    return {"world": kind, "try": t, "shuffled": shuffled(codes, y, t), **{k: d.get(k) for k in ("word", "K", "L", "measures", "r2")}}


def toy(a):
    rows = []
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(attempt, [(k, t, a.people, a.draws) for t in range(a.tries) for k in ("own", "shared", "uneven", "faint")]):
            rows.append(row)
            print(json.dumps(row), flush=True)
    hit = {k: sum(r["word"] == "promising" for r in rows if r["world"] == k) for k in ("own", "shared", "uneven", "faint")}
    out = {"promising": hit, "tries": a.tries, "passes": hit["own"] >= 0.8 * a.tries and max(hit["shared"], hit["uneven"]) <= 0.05 * a.tries, "rows": rows}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("TOY", hit, "PASSES" if out["passes"] else "FAILS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["toy"])
    p.add_argument("out")
    p.add_argument("--tries", type=int, default=20)
    p.add_argument("--people", type=int, default=431)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    toy(p.parse_args())
