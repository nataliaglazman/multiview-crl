"""Held-out volunteer and anatomy comparison. Refit each constrained reader exactly."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

import data473 as D


def penalties(x, y):
    """Stage 439's intact per-target penalty selection, ten folds in the 710."""
    grid = D.S.RIDGE
    err = np.zeros((len(grid), y.shape[1]))
    for f in range(10):
        test = np.arange(len(x)) % 10 == f
        z = (x - x[~test].mean(0)) / (x[~test].std(0) + 1e-9)
        t = y - y[~test].mean(0)
        e, u = np.linalg.eigh(z[~test] @ z[~test].T / z.shape[1])
        a, b = z[test] @ z[~test].T / z.shape[1] @ u, u.T @ t[~test]
        for j, r in enumerate(grid):
            err[j] += ((a @ (b / (np.maximum(e, 0) + r)[:, None]) - t[test]) ** 2).sum(0)
    return grid[err.argmin(axis=0)]


def correction(u, q):
    """Columns for the nested constrained ridge updates. u = inverse penalized Gram."""
    a = u @ q
    chol = np.linalg.cholesky(q.T @ a)
    return tuple(solve_triangular(chol, b.T, lower=True, check_finite=False).T for b in (a, q))


class Reader:
    def __init__(self, x, z, y, held, delta):
        self.z = z[~held]
        self.new = np.vstack([z[held], delta])
        self.mean = y[~held].mean(0)
        self.n = int(held.sum())
        self.lam = penalties(x[~held], y[~held])
        self.blocks = []
        self.base = np.empty((len(self.new), y.shape[1]))
        h = self.z.T @ self.z
        d = z.shape[1]
        for r in np.unique(self.lam):
            cols = np.flatnonzero(self.lam == r)
            u = cho_solve(cho_factor(h + np.eye(d) * r * d), np.eye(d))
            w = u @ (self.z.T @ (y[~held][:, cols] - self.mean[cols]))
            self.blocks.append((cols, u, w))
            self.base[:, cols] = self.new @ w
        self.base[: self.n] += self.mean

    def predict(self, q):
        # The constrained minimizer is W - UQ (Q' UQ)^-1 Q' W.
        # Cholesky gives all nested prefixes in a single pass.
        parts = []
        for cols, u, w in self.blocks:
            a, b = correction(u, q)
            parts.append((cols, self.new @ a, b.T @ w))
        p = self.base.copy()
        start = 0
        for k in D.KS:
            stop = k * q.shape[1] // 16
            for cols, a, b in parts:
                p[:, cols] -= a[:, start:stop] @ b[start:stop]
            yield p.copy()
            start = stop


def splits(n):
    a = []
    for i in range(D.SPLITS):
        order = np.random.default_rng([473, 100, i]).permutation(n)
        fold = np.zeros(n, int)
        fold[order[::2]] = 1
        a.append(fold)
    return np.stack(a)


class Volunteers:
    """Estimate shared change only from two different volunteers tested together."""

    def __init__(self, ii, jj):
        self.n = n = ii.max() + 1
        self.ii = ii
        self.halves = splits(n)
        self.same = (self.halves[:, :, None] == self.halves[:, None, :]).astype(float)
        self.same[:, np.arange(n), np.arange(n)] = 0.0
        self.boot = np.vstack([np.full(n, 1 / n), D.resamples(n)])
        self.w = np.zeros((len(ii), n))
        self.w[np.arange(len(ii)), ii] = 1.0 / np.bincount(ii)[ii]
        self.by_group = [np.flatnonzero(jj == j) for j in np.flatnonzero(np.bincount(jj) >= 8)]
        assert len(self.by_group) == (1 if n == 147 else 24)
        self.den = self.grams(self.same.sum(0))
        self.direct = self.grams(np.ones((n, n)) - np.eye(n))

    def grams(self, m):
        return [m[np.ix_(self.ii[i], self.ii[i])] for i in self.by_group]

    def shared(self, shifts, boot, direct=False):
        # For each scanner pair, pool eligible person-pairs over the five splits.
        # Multiplicity weights never let a volunteer be their own second person.
        all_f = []
        for i, den in zip(self.by_group, self.direct if direct else self.den):
            q = shifts[:, i, :]
            h = np.matmul(q, q.transpose(0, 2, 1)) / q.shape[2]
            if len(shifts) == 1:
                num = h[0] * den
            else:
                ix = self.ii[i]
                num = (h * self.same[:, ix][:, :, ix]).sum(0)
            b = self.boot[: None if boot else 1, self.ii[i]]
            bot = ((b @ den) * b).sum(1)
            top = ((b @ num) * b).sum(1)
            all_f.append(np.divide(top, bot, out=np.full_like(top, np.nan), where=bot > 0))
        return np.sqrt(np.maximum(np.nanmean(all_f, 0), 0))

    def metrics(self, dist, shifts, boot):
        a = self.boot[: None if boot else 1]
        ratio = a @ (self.w.T @ dist.mean(0))
        rms = np.sqrt(a @ (self.w.T @ (shifts**2).mean((0, 2))))
        return np.stack([ratio, self.shared(shifts, boot), rms], 1)


def trial(n, task, c, rows, held, y, w):
    x, z, delta, ii, jj = D.design(c, rows, held, task)
    pub = Volunteers(ii, jj)
    reader = Reader(x, z, y, held, delta)
    ntest = int(held.sum())
    boot = np.vstack([np.full(ntest, 1 / ntest), D.resamples(ntest)])
    v = z.shape[1] // 512
    d0 = np.square(delta).sum(1)
    spread = np.square(reader.z).sum() / len(reader.z)

    # Independent ADNI test. Direction fitting can use all public volunteers.
    def amat(p, do_boot):
        return D.scores(y[held], p[:ntest], w, boot if do_boot else boot[:1])

    def changes(p):
        return p[ntest:, :253] / p[:ntest, :253].std(0)

    def process(q):
        removed = np.square(reader.z @ q).sum(0).cumsum() / len(reader.z)
        diff = np.square(delta @ q).cumsum(1)
        for k, p in zip(D.KS, reader.predict(q)):
            j = k * v - 1
            left = spread - removed[j]
            yield p, (d0 - diff[:, j]) / (2 * left), changes(p), left / spread

    base = reader.base
    raw_shift = changes(base)[None]
    # Stage 471 measured in units of actual outcomes. The planned test uses units of predictions.
    direct = pub.shared((base[ntest:, :253] / y[held, :253].std(0))[None], False, True)[0]
    no = np.hstack(
        [pub.metrics((d0 / (2 * spread))[None], raw_shift, True), amat(base, True), np.ones((len(boot), 1))]
    )
    dist = np.empty((5, D.SPLITS, len(delta)))
    shifts = np.empty((*dist.shape, 253))
    for j, f in enumerate(pub.halves):
        for side in (0, 1):
            use = f[ii] == side
            assert not set(ii[use]).intersection(ii[~use])
            for a, (_, d, s, _) in enumerate(process(D.basis(delta[~use]))):
                dist[a, j, use], shifts[a, j, use] = d[use], s[use]
    scans = [pub.metrics(d, s, True) for d, s in zip(dist, shifts)]
    learned = []
    for m, (p, _, _, left) in zip(scans, process(D.basis(delta))):
        learned.append(np.hstack([m, amat(p, True), np.full((len(boot), 1), left)]))
    rand, paired = [], []
    for draw in range(D.NR):
        r = []
        for k, (p, d, s, left) in zip(D.KS, process(D.basis(delta, draw))):
            resample = k == D.MAIN[task]
            m = pub.metrics(d[None], s[None], resample)
            a = np.hstack([m, amat(p, resample), np.full((len(m), 1), left)])
            r.append(a[0])
            if resample:
                paired.append(a)
        rand.append(r)
    result = dict(
        intact=no,
        learned=np.stack(learned),
        random=np.array(rand),
        control=np.mean(paired, 0),
        direct=np.array(direct),
    )
    assert all(np.isfinite(x).all() for x in result.values())
    print("Scored", *n, task, "original shift", round(direct, 5), flush=True)
    return result


def main():
    start = time.time()
    held, y, w, folds, at, rows = D.people()
    codes = D.encode(at, rows)
    saved = {}
    expected = dict(motion=[0.3200, 0.3395, 0.3331], scanner=[0.2901, 0.3187, 0.2971])
    with ThreadPoolExecutor(max_workers=5) as pool:
        for task in D.MAIN:
            pieces = list(pool.map(lambda n: trial(n, task, codes[n], rows, held, y, w), D.NETS))
            for key in pieces[0]:
                a = np.stack([p[key] for p in pieces])
                saved[task + "_" + key] = a.reshape(3, 3, *a.shape[1:])
            got = saved[task + "_direct"].mean(1)
            assert np.max(np.abs(got - expected[task])) < 0.00015, got
            np.savez(D.HERE / "linear.npz", **saved)
            print(task, "done", round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    main()
