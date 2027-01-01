"""bends/RULES.md: what A and B share."""
import numpy as np


def bends(x):
    """People x K loud things -> K(K+1)/2 squares and products."""
    i, j = np.triu_indices(x.shape[1])
    return x[:, i] * x[:, j]


def targets(train, new):
    """Loud things and bends, defined on `train`: (train loud, new loud, train bends, new bends)."""
    m, s = train.mean(0), train.std(0)
    a, b = (train - m) / s, (new - m) / s
    p, q = bends(a), bends(b)
    one = lambda x: np.c_[np.ones(len(x)), x]
    w = np.linalg.lstsq(one(a), p, rcond=None)[0]
    p, q = p - one(a) @ w, q - one(b) @ w
    m, s = p.mean(0), p.std(0)
    return a, b, (p - m) / s, (q - m) / s


def line(x, y, new, inside=False):
    """Ridge, one penalty per column of y by leave-one-out. Predictions for `new` (and the leave-one-out ones of x)."""
    x, new = np.asarray(x, np.float64), np.asarray(new, np.float64)
    m, s = x.mean(0), x.std(0)
    on = s > 1e-6 * max(s.max(), 1e-30)
    x, new = (np.clip((q[:, on] - m[on]) / s[on], -20, 20) for q in (x, new))
    m, c, n = x.mean(0), y.mean(0), len(x)
    u, s, vt = np.linalg.svd(x - m, full_matrices=False)
    uy, best = u.T @ (y - c), None
    out = np.full(y.shape[1], np.inf)
    keep, loo = np.zeros((len(s), y.shape[1])), np.zeros_like(y, dtype=float)
    for lam in s[0]**2 * np.logspace(-9, 1, 41):
        h = s**2 / (s**2 + lam)
        e = (y - c - u @ (h[:, None] * uy)) / (1 - 1 / n - (u**2) @ h)[:, None]
        q = (e**2).mean(0)
        k = q < out
        out[k], keep[:, k], loo[:, k] = q[k], (s / (s**2 + lam))[:, None] * uy[:, k], (y - e)[:, k]
    got = c + (new - m) @ (vt.T @ keep)
    return (got, loo) if inside else got


def r2(y, p, w=None):
    """Per column, about the mean of the scored people; w: draws x people counts -> draws x columns."""
    if w is None:
        return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    n = w.sum(1, keepdims=True)
    return 1 - (w @ (y - p) ** 2) / (w @ y**2 - (w @ y) ** 2 / n)


def folds(x, y, k=5, seed=0):
    """Predictions for everyone, k folds within x."""
    from sklearn.model_selection import KFold
    out = np.empty_like(y, dtype=float)
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(x):
        out[te] = line(x[tr], y[tr], x[te])
    return out
