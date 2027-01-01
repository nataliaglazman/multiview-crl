"""How many extra scan pairs does the autoencoder need? (Rules approved 25 Dec 2026, before this code or any result.) Shared by the
practice run (sim_pairs.py) and the scorer, so the two cannot drift. Stage 336's swap336.py gives the scaling and the resampling.
All work is in standardized units; the means and spreads come from all training people, which needs no pairs."""
import numpy as np

import swap336 as W

SIZES = (0, 25, 50, 100, 200, 400, 710, 1121)
DRAWS, DRAW_SEED = 20, 337
PATTERNS = (8, 16, 32, 64)
MARGIN, KEPT = .10, .90
FEWER = 100  # caught up with this many pairs or fewer: contrastive saves little


def ridge(x, y):
    """Ridge without an intercept, one penalty per column of y by leave-one-out. Returns (weights, left-out error of each column, left-out predictions)."""
    n, u = x.shape
    if n >= u:
        d2, v = np.linalg.eigh(x.T @ x)
        ok = d2 > 1e-10 * d2[-1]
        d2, v = d2[ok], v[:, ok]
        left = x @ (v / np.sqrt(d2))
    else:
        d2, left = np.linalg.eigh(x @ x.T)
        ok = d2 > 1e-10 * d2[-1]
        d2, left = d2[ok], left[:, ok]
        v = x.T @ (left / np.sqrt(d2))
    ly, sq = left.T @ y, left**2
    best, scale, out = np.full(y.shape[1], np.inf), np.zeros((len(d2), y.shape[1])), np.zeros(y.shape)
    for penalty in W.MAP_PENALTIES:
        keep = d2 / (d2 + penalty)
        miss = (y - left @ (keep[:, None] * ly)) / (1 - sq @ keep)[:, None]
        error = (miss**2).mean(0)
        better = error < best
        best[better], out[:, better] = error[better], y[:, better] - miss[:, better]
        scale[:, better] = (np.sqrt(d2) / (d2 + penalty))[:, None]
    return v @ (scale * ly), best, out


class Direction:
    """One scan type's codes (source) carried to the other's (target). source, target: (training people, units);
    readable, y: the training people with measures, and the measures."""

    def __init__(self, source, target, readable, y):
        self.sm, self.ss = source.mean(0), source.std(0) + 1e-12
        self.tm, self.ts = target.mean(0), target.std(0) + 1e-12
        self.x, self.y = (source - self.sm) / self.ss, (target - self.tm) / self.ts
        self.cov = self.x.T @ self.x / len(source)
        top = lambda a: np.linalg.eigh(a.T @ a)[1][:, ::-1][:, :max(PATTERNS)]
        self.px, self.py = top(self.x), top(self.y)  # main patterns, from all training people; no pairs needed
        self.sx, self.sy = self.x @ self.px, self.y @ self.py
        self.measures = np.full((len(source), y.shape[1]), np.nan)
        self.measures[readable] = (y - y.mean(0)) / (y.std(0) + 1e-12)
        self.read = ridge(self.y[readable], self.measures[readable])[0]  # a linear reader, only to choose between mappings

    def learn(self, pairs, order=None):
        """The best of no mapping, unit ridge and ridge between main patterns, each ridge also with every unit's spread restored (ridge
        shrinks it). Best: a linear reader's answers from the left-out mapped codes come closest to the measures of these pairs alone.
        order: the target people the pairs are matched with (shuffled, for the check)."""
        other = pairs if order is None else order
        if not len(pairs):
            return "none", None
        x, y, has = self.x[pairs], self.y[other], ~np.isnan(self.measures[other, 0])
        found, miss = [], lambda codes: float(((codes[has] @ self.read - self.measures[other][has]) ** 2).mean())
        found.append((miss(x), "none", None))
        b, _, out = ridge(x, y)
        maps = [("units", b, out)]
        for k in PATTERNS:
            b, _, out = ridge(self.sx[pairs, :k], self.sy[other, :k])
            back = self.py[:, :k].T
            maps.append((f"patterns{k}", self.px[:, :k] @ b @ back, out @ back))
        for how, b, out in maps:
            spread = np.sqrt(np.einsum("ij,ij->j", b, self.cov @ b)) + 1e-6
            found += [(miss(out), how, b), (miss(out / spread), how + " spread", b / spread)]
        return min(found, key=lambda f: f[0])[1:]

    def carry(self, new, b):
        z = (new - self.sm) / self.ss
        return (z if b is None else z @ b) * self.ts + self.tm


def draws(n_train, size, how_many=DRAWS):
    """The random sets of pairs of one size: the same for every model, run and direction."""
    if size in (0, n_train):
        return [np.arange(size)]
    return [np.random.default_rng([DRAW_SEED, size, i]).permutation(n_train)[:size] for i in range(how_many)]


def one_run(train, new, readable, y, y_new, predict, idx, keep, sizes=SIZES, how_many=DRAWS, shuffled=True):
    """train, new: (2 scan types, people, units); readable: the training people with measures y, who fit the reader.
    Returns {"same" | size | "shuffled": (mean R2, its resamples)}, averaged over directions and draws, and the mappings chosen."""
    got, chosen = {}, {}
    n = train.shape[1]
    plan = [(size, p, None) for size in sizes for p in draws(n, size, how_many)]
    if shuffled:
        plan.append(("shuffled", np.arange(n), np.random.default_rng(DRAW_SEED).permutation(n)))
    for v in range(2):
        d, rows = Direction(train[1 - v], train[v], readable, y), [("same", new[v])]
        for size, p, order in plan:
            how, b = d.learn(p, order)
            chosen.setdefault(str(size), []).append(how)
            rows.append((size, d.carry(new[1 - v], b)))
        fit, stack = W.scaled(train[v][readable], np.concatenate([r for _, r in rows]))
        pred = np.split(predict(fit, stack, y)["kernel"], len(rows))
        for (way, _), p in zip(rows, pred):
            r2 = 1 - ((y_new - p) ** 2).sum(0) / ((y_new - y_new.mean(0)) ** 2).sum(0)
            got.setdefault(way, []).append((r2[keep].mean(), W.boot_r2(y_new[:, keep], p[:, keep], idx).mean(1)))
    return {way: (float(np.mean([a for a, _ in x])), np.mean([b for _, b in x], 0)) for way, x in got.items()}, chosen


def share_gap(con, auto, size):
    """con, auto: run -> one_run's scores. Contrastive's share kept with no pairs minus the autoencoder's at this size."""
    share = lambda r, w: (r[w][0] / r["same"][0], r[w][1] / r["same"][1])
    c, a = {s: share(r, 0) for s, r in con.items()}, {s: share(r, size) for s, r in auto.items()}
    mid = lambda q, i: np.median([x[i] for x in q.values()], 0)
    return {"point": float(mid(c, 0) - mid(a, 0)), "interval": W.interval(mid(c, 1) - mid(a, 1)), "pairs": [float(x[0] - z[0]) for x in c.values() for z in a.values()],
            "contrastive": {str(s): float(x[0]) for s, x in c.items()}, "autoencoder": {str(s): float(x[0]) for s, x in a.items()}}


def counts(g):
    return g["point"] >= MARGIN and g["interval"][0] > 0 and min(g["pairs"]) > 0


def read(con, auto, sizes=SIZES):
    """The rules: the share gap at every size, the size at which the autoencoder has caught up (None: never), and the words."""
    g = {size: share_gap(con, auto, size) for size in sizes}
    yes, caught = [counts(g[s]) for s in sizes], None
    for i in range(len(sizes)):
        if not any(yes[i:]):
            caught = sizes[i]
            break
    kept = list(g[sizes[0]]["contrastive"].values())
    if min(kept) < KEPT:
        words = "The claim fails: contrastive does not keep 90% without pairs in every run"
    elif caught is None:
        words = "Contrastive carries over in a way that a linear mapping cannot give the autoencoder"
    elif caught == 0:
        words = "No advantage"
    elif caught <= FEWER:
        words = "Contrastive saves little; a small paired set does the same job"
    else:
        words = f"Contrastive saves collecting {caught} extra pairs, or the mapping step"
    return {"gaps": g, "counts": dict(zip(sizes, yes)), "caught up at": caught, "words": words}
