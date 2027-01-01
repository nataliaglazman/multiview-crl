"""Linear adjustment for 25,300 simulated studies on the 272 held-out people."""

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch

from linear473 import correction, D
import bias304 as F


def gpu(a):
    return torch.as_tensor(a, dtype=torch.float64, device="cuda")


def draws(y):
    m = (y - y.mean(0)) / y.std(0)
    assert F.K == 100
    a, b = zip(*(F.studies(m[:, i], name) for i, name in enumerate(D.X.NAMES)))
    return np.hstack(a + b)


def fit(z, held, targets):
    """Generalized cross-validation, per simulated outcome and treatment on the 710."""
    x, new = z[~held], z[held]
    fit = gpu(targets[~held])
    avg = fit.mean(0)
    fit -= avg
    e, p = np.linalg.eigh(x @ x.T / x.shape[1])
    # The unpenalized intercept costs one degree of freedom.
    ridge = D.S.RIDGE
    remain = ridge[:, None] / (ridge[:, None] + np.maximum(e, 0)[None])
    scale = remain.sum(1) - 1
    err = gpu((remain / scale[:, None]) ** 2) @ (gpu(p.T) @ fit).square()
    pick = err.argmin(0).cpu().numpy()
    h = x.T @ x
    xty = gpu(x.T) @ fit
    test = gpu(new)
    parts = []
    res = gpu(targets[held]) - avg
    for j in np.unique(pick):
        cols = np.flatnonzero(pick == j)
        a = h + np.eye(x.shape[1]) * (x.shape[1] * ridge[j])
        u = cho_solve(cho_factor(a), np.eye(len(a)))
        idx = torch.as_tensor(cols, device=fit.device)
        w = gpu(u) @ xty.index_select(1, idx)
        res.index_add_(1, idx, -(test @ w))
        parts.append((idx, u, w))
    return res, parts


def experiment(c, task, w, held, rows, targets):
    _, z, delta, _, _ = D.design(c, rows, held, task)
    test = z[held]
    base, blocks = fit(z, held, targets)
    boot = gpu(np.vstack([np.full(len(test), 1 / len(test)), D.resamples(len(test))]))
    weights = gpu(w["all"])

    def score(r, draws=True):
        a, y = r.chunk(2, dim=1)
        b = boot if draws else boot[:1]
        left = (b @ (a * y)) / (b @ (a * a)) - 1
        return (left.view(len(b), 253, F.K).mean(2) @ weights).cpu().numpy()

    saved = {"intact": score(base)}
    random, paired = [], []
    for i in [None, *range(D.NR)]:
        q = D.basis(delta, i)
        res = base.clone()
        updates = []
        for idx, u, wgt in blocks:
            a, b = correction(u, q)
            updates.append((idx, gpu(test @ a), gpu(b.T) @ wgt))
        start = 0
        grid = []
        for k in D.KS:
            stop = k * q.shape[1] // 16
            for idx, a, b in updates:
                res.index_add_(1, idx, a[:, start:stop] @ b[start:stop])
            start = stop
            val = score(res, i is None or k == D.MAIN[task])
            if i is None:
                grid.append(val)
            else:
                grid.append(val[0])
                if k == D.MAIN[task]:
                    paired.append(val)
        if i is None:
            saved["learned"] = np.stack(grid)
        else:
            random.append(grid)
    saved["random"] = np.stack(random)
    saved["control"] = np.mean(paired, 0)
    assert all(np.isfinite(v).all() for v in saved.values())
    return saved


def main():
    start = time.time()
    held, y, w, folds, at, rows = D.people()
    codes = D.encode(at, rows)
    targets = draws(y[:, :253])
    a, t = np.split(targets[held], 2, axis=1)
    price = F.price(np.ones((1, len(a))), a, t).reshape(253, F.K).mean(1) @ w["all"]
    saved = {"unadjusted": np.array(price)}
    print("Unadjusted bias", price, flush=True)
    for task in D.MAIN:
        pieces = []
        for n in D.NETS:
            pieces.append(experiment(codes[n], task, w, held, rows, targets))
            print("Bias", task, *n, round(time.time() - start, 1), flush=True)
        for key in pieces[0]:
            a = np.stack([p[key] for p in pieces])
            saved[task + "_" + key] = a.reshape(3, 3, *a.shape[1:])
        np.savez(D.HERE / "bias.npz", **saved)
    print("Bias complete", flush=True)


if __name__ == "__main__":
    main()
