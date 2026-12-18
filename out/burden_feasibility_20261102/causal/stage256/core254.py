"""Stage 254's repaired reader N (rules in causal/stage254/NOTES.md, written 17 Dec before this code).

One RBF kernel per block of 64 components (the box; the whole brain; an arm's three extra blocks), joined by weights on
the simplex in steps of 1/4, the extra weight split evenly over the extra blocks. One gamma and one scaling for every
block of a fit. In each outer fold each measure takes the scaling, gamma, alpha and weights with the best mean R2 over
KFold(3) of the fitting rows (score212 / core235's inner folds); ties go to fewer blocks, then to the larger alpha.
The box is chosen the same way, per measure (`chosen`). Held-out rows enter no choice and no fit.

Arms: B (the box), X (box and whole brain), P (X and the middle parcels), Y (X and further whole-brain components).
Held to the old grid, even scaling and arm B, this is core235.reads_folds (test_core254.py).
"""

import numpy as np

GAMMAS = (3e-4, 1e-3, 3e-3, 1e-2)
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0)
SCALINGS = ("even", "kept")
INNER = 3
TRIPLES = tuple((b / 4, w / 4, (4 - b - w) / 4) for b in range(4, -1, -1) for w in range(4 - b, -1, -1))
EXTRA_ARMS = ("P", "Y")


def scaled(block, scaling):
    """Centred over all rows; "even": every component to unit variance (crop_gate.standardized); "kept": the block
    divided by the root of its mean component variance, so leading components count more."""
    x = np.asarray(block, np.float64)
    x = x - x.mean(0)
    var = x.var(0)
    if scaling == "even":
        return x / np.where(var > 0, np.sqrt(var), 1.0)
    return x / np.sqrt(var.mean())


def sq_dists(x):
    s = (x * x).sum(1)
    d = s[:, None] + s[None] - 2 * x @ x.T
    np.maximum(d, 0, out=d)
    np.fill_diagonal(d, 0.0)
    return d


def solve(k, alpha, y):
    from scipy import linalg
    from scipy.linalg import lapack

    a = np.array(k, order="F")
    a.flat[:: len(a) + 1] += alpha
    _, x, info = lapack.dposv(a, y, lower=1, overwrite_a=1)
    if info != 0:
        a = np.array(k)
        a.flat[:: len(a) + 1] += alpha
        x = linalg.lstsq(a, y)[0]
    return x


def n_blocks(triple, n_extra):
    b, w, e = triple
    return int(b > 0) + int(w > 0) + (n_extra if e > 0 else 0)


def read_chain(box, whole, extras, targets, splits, gammas=GAMMAS, alphas=ALPHAS, scalings=SCALINGS, triples=TRIPLES):
    """One box with its chain. box, whole: (n, 64) (whole may be None); extras: {"P": [blocks], "Y": [blocks]} (may be
    empty); targets[f]: split f's fitting rows' training targets. Returns {arm: {"pred": (n, m), "inner": (folds, m),
    "picks": picks[f][c] = (scaling, gamma, alpha, triple)}}. Arm B is always read; X needs `whole`."""
    from sklearn.model_selection import KFold

    n, m = len(box), targets[0].shape[1]
    arms = ["B"] + (["X"] if whole is not None else []) + [a for a in EXTRA_ARMS if a in extras]
    n_extra = {a: len(extras[a]) for a in extras}
    shared = [t for t in triples if t[2] == 0 and (whole is not None or t[1] == 0)]
    keys = [(None, t) for t in shared] + [(a, t) for a in extras for t in triples if t[2] > 0]
    table = {}  # (source, triple, scaling, gamma) -> (folds, alphas, m)
    dist = {}
    inner_splits = [[(tr[a], tr[b], a, b) for a, b in KFold(INNER).split(tr)] for tr, _ in splits]

    def kernel(parts, source, triple, scaling, g):
        b, w, e = triple
        k = np.zeros((n, n))
        if b:
            k += b * parts["box"]
        if w:
            k += w * parts["whole"]
        if e:
            k += e * parts[source]
        return k

    def parts_of(scaling, g):
        d = dist[scaling]
        out = {"box": np.exp(-g * d["box"])}
        if whole is not None:
            out["whole"] = np.exp(-g * d["whole"])
        for a in extras:
            out[a] = sum(np.exp(-g * x) for x in d[a]) / len(d[a])
        return out

    for s in scalings:
        dist[s] = {"box": sq_dists(scaled(box, s)), **{a: [sq_dists(scaled(x, s)) for x in extras[a]] for a in extras}}
        if whole is not None:
            dist[s]["whole"] = sq_dists(scaled(whole, s))
        for g in gammas:
            parts = parts_of(s, g)
            for source, t in keys:
                k = kernel(parts, source, t, s, g)
                sc = np.zeros((len(splits), len(alphas), m))
                for f, folds in enumerate(inner_splits):
                    for a, b, ia, ib in folds:
                        kaa, kba = k[np.ix_(a, a)], k[np.ix_(b, a)]
                        ya, yb = targets[f][ia], targets[f][ib]
                        total = ((yb - yb.mean(0)) ** 2).sum(0)
                        for j, al in enumerate(alphas):
                            sc[f, j] += (1 - ((yb - kba @ solve(kaa, al, ya)) ** 2).sum(0) / total) / INNER
                table[(source, t, s, g)] = sc

    out = {}
    for arm in arms:
        options = [(source, t, s, g, j) for source, t in keys for s in scalings for g in gammas
                   for j in range(len(alphas))
                   if (arm == "B" and source is None and t == (1.0, 0.0, 0.0)) or (arm != "B" and source in (None, arm))]
        options.sort(key=lambda o: (n_blocks(o[1], n_extra.get(arm, 0)), -alphas[o[4]]))
        out[arm] = {"pred": np.zeros((n, m)), "inner": np.zeros((len(splits), m)), "picks": []}
        for f in range(len(splits)):
            scores = np.stack([table[o[:4]][f, o[4]] for o in options])
            best = scores.argmax(0)
            out[arm]["inner"][f] = scores[best, np.arange(m)]
            out[arm]["picks"].append([options[i] for i in best])

    fits = {}  # each distinct choice is refitted once per outer fold
    for arm in arms:
        for f, row in enumerate(out[arm]["picks"]):
            for c, o in enumerate(row):
                fits.setdefault(o[:4], {}).setdefault((f, o[4]), set()).add((arm, c))
    for (source, t, s, g), jobs in fits.items():
        k = kernel(parts_of(s, g), source, t, s, g)
        for (f, j), users in jobs.items():
            tr, te = splits[f]
            cols = sorted({c for _, c in users})
            p = k[np.ix_(te, tr)] @ solve(k[np.ix_(tr, tr)], alphas[j], targets[f][:, cols])
            for arm, c in users:
                out[arm]["pred"][te, c] = p[:, cols.index(c)]
    for arm in arms:
        out[arm]["picks"] = [[(o[2], o[3], alphas[o[4]], o[1]) for o in row] for row in out[arm]["picks"]]
    return out


def chosen(preds, inners, splits):
    """A box per measure: in each outer fold each measure's held rows are predicted by the box with its best inner
    score. preds, inners: lists over boxes. Returns (predictions, picks[f][c] = the box's index)."""
    p, picks = np.zeros_like(preds[0]), []
    for f, (_, te) in enumerate(splits):
        best = np.stack([x[f] for x in inners]).argmax(0)
        picks.append(best.tolist())
        for c, b in enumerate(best):
            p[te, c] = preds[b][te, c]
    return p, picks


def group_read(t, p, cols, w, idx=None):
    """score212.read_of: per-measure R2 (the standardized targets' own variance below), weighted by w."""
    a, b = (t[:, cols], p[:, cols]) if idx is None else (t[idx][:, cols], p[idx][:, cols])
    r = 1 - ((a - b) ** 2).mean(0) / a.var(0)
    return float((np.asarray(w) * r).sum() / np.sum(w))


def paired(t, pa, pb, cols, w, seed, resamples=1000):
    """(gain, low, high): read(a) - read(b) and its 95% interval over paired subject resamples."""
    rng = np.random.default_rng(seed)
    n = len(t)
    d = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, n, n)
        d[i] = group_read(t, pa, cols, w, idx) - group_read(t, pb, cols, w, idx)
    return (group_read(t, pa, cols, w) - group_read(t, pb, cols, w), *(float(q) for q in np.percentile(d, [2.5, 97.5])))


def r254b(p_x, p_y, m):
    """R254b for one group from (gain, low, high) of P - X and P - Y."""
    if p_x[0] >= m and p_x[1] > 0:
        return "the middle scales add" if p_y[1] > 0 else "more of the brain, not scale"
    return "no gain of m" if p_x[2] < m else "unresolved"
