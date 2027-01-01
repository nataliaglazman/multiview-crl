"""Stage 386 (rules: RULES.md): the six ways to combine 16 region codes. Everything is fitted on the fitting people only.

    p = predict(way, input, a_fit, b_fit, a_held, b_held, y_fit)      a, b: T1 and FLAIR codes, people x (16 * 32); input: average | side | T1 | FLAIR
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

REGIONS, RIDGE = 16, tuple(np.logspace(-3, 5, 17))  # stage 260's penalties
WAYS, INPUTS = ("W0", "W1", "W2", "W3", "W4", "W5"), ("average", "side")
SHRINK, WIDTHS, PARTS = (.01, .1, .3, 1., 3.), (.0625, .125, .25, .5, 1.), (.1, .3, .6, .9)
INNER = 5


def scaled(fit, held):
    m, s = fit.mean(0), fit.std(0) + 1e-12
    return (fit - m) / s, (held - m) / s


def weight_sets():
    """249 sets of region weights with mean 1; the first is all equal."""
    r = np.random.default_rng(386)
    one = [np.where(np.arange(REGIONS) == i, e, 1.) for e in (2, 5, 20) for i in range(REGIONS)]
    w = np.vstack([np.ones(REGIONS), one, r.dirichlet([.3] * REGIONS, 100), r.dirichlet([1.] * REGIONS, 100)])
    return w / w.mean(1, keepdims=True)


class Ridge:
    """Ridge with an intercept on a similarity matrix (or on numbers), every penalty's leave-one-out error in closed form."""

    def __init__(self, k_fit=None, k_held=None, x_fit=None, x_held=None, size=1.):
        if x_fit is not None:
            m = x_fit.mean(0)
            self.u, s, vt = np.linalg.svd(x_fit - m, full_matrices=False)
            self.s2, self.to = s**2 * size, ((x_held - m) @ vt.T) * s * size
        else:
            c = k_fit.mean(0)
            s2, self.u = np.linalg.eigh(k_fit - c - c[:, None] + c.mean())
            self.s2 = np.maximum(s2, 0) * size
            self.to = lambda: (k_held - k_held.mean(1, keepdims=True) - c + c.mean()) @ self.u * size  # only worked out if this matrix is used

    def errors(self, y):
        """(penalties, measures): the summed squared leave-one-out errors."""
        self.mean, y = y.mean(0), y - y.mean(0)
        self.p, square, out = self.u.T @ y, self.u**2, []
        for a in RIDGE:
            d = self.s2 / (self.s2 + a)
            out.append((((y - self.u @ (d[:, None] * self.p)) / (1 - square @ d - 1 / len(y))[:, None]) ** 2).sum(0))
        return np.array(out)

    def predict(self, which, cols=slice(None)):
        to = self.to() if callable(self.to) else self.to
        return self.mean[cols] + to @ (self.p[:, cols] / (self.s2[:, None] + np.asarray(RIDGE)[which]))


def best_of(models, y):
    """Per measure, the model and penalty with the lowest leave-one-out error. models: an iterable of Ridge; two passes would double the work, so the best so far is kept."""
    low, pred, pick = np.full(y.shape[1], np.inf), None, np.zeros((y.shape[1], 2), int)
    for i, m in enumerate(models):
        e = m.errors(y)
        which, e = e.argmin(0), e.min(0)
        cols = np.flatnonzero(e < low * (1 - 1e-12))
        if len(cols):
            p = m.predict(which[cols], cols)
            pred = np.zeros((len(p), y.shape[1])) if pred is None else pred
            pred[:, cols], low[cols], pick[cols] = p, e[cols], np.column_stack([np.full(len(cols), i), which[cols]])
    return pred, pick


def one_ridge(x_fit, x_held, y, size=1.):
    return best_of([Ridge(x_fit=x_fit, x_held=x_held, size=size)], y)


# --- agreement of the two scans -------------------------------------------------------------------------------------------


def cca(x, y, shrink):
    """Regularised CCA of scaled x and y: the directions, strongest first."""
    n, p = x.shape
    lx, ly = (np.linalg.cholesky(v.T @ v / n + shrink * (v**2).sum() / n / p * np.eye(p)) for v in (x, y))
    m = solve_triangular(ly, solve_triangular(lx, x.T @ y / n, lower=True).T, lower=True).T
    u, _, vt = np.linalg.svd(m)
    return solve_triangular(lx.T, u), solve_triangular(ly.T, vt.T)


def measured(n, p):
    """How many directions n people can show at all. Past that their basis is arbitrary, so they get agreement 0."""
    return min(n - 1, p)


def agreement(x, y):
    """The shrinkage, and each direction's agreement in people left out (below 0: 0)."""
    n, best = len(x), None
    parts = np.array_split(np.random.default_rng([386, 3]).permutation(n), INNER)
    for s in SHRINK:
        r = []
        for h in parts:
            f = np.setdiff1d(np.arange(n), h)
            (xf, xh), (yf, yh) = scaled(x[f], x[h]), scaled(y[f], y[h])
            a, b = cca(xf, yf, s)
            u, v = xh @ a, yh @ b
            u, v = u - u.mean(0), v - v.mean(0)
            r.append((u * v).sum(0) / np.sqrt((u**2).sum(0) * (v**2).sum(0) + 1e-300))
        r = np.maximum(np.mean(r, 0), 0)
        r[measured(n - max(len(h) for h in parts), x.shape[1]):] = 0
        if best is None or (r**2).sum() > best[0]:
            best = (r**2).sum(), s, r
    return best[1], best[2]


def agreeing(a_fit, b_fit, a_held, b_held, how, blocks):
    """The agreement-weighted numbers: people x directions, fitted without labels."""
    out = []
    for c in blocks:
        (a, ah), (b, bh) = scaled(a_fit[:, c], a_held[:, c]), scaled(b_fit[:, c], b_held[:, c])
        s, r = agreement(a_fit[:, c], b_fit[:, c])
        wa, wb = cca(a, b, s)
        (u, uh), (v, vh) = scaled(a @ wa, ah @ wa), scaled(b @ wb, bh @ wb)
        pair = {"average": [((u + v) / 2, (uh + vh) / 2)], "side": [(u, uh), (v, vh)], "T1": [(u, uh)], "FLAIR": [(v, vh)]}[how]
        out += [(f * r, h * r) for f, h in pair]
    return np.hstack([f for f, _ in out]), np.hstack([h for _, h in out])


# --- the ways --------------------------------------------------------------------------------------------------------------


def joined(a_fit, b_fit, a_held, b_held, how):
    """Scaled numbers, and which columns belong to which region."""
    (a, ah), (b, bh) = scaled(a_fit, a_held), scaled(b_fit, b_held)
    if how == "average":
        x, xh = scaled((a + b) / 2, (ah + bh) / 2)
    else:
        x, xh = {"side": (np.hstack([a, b]), np.hstack([ah, bh])), "T1": (a, ah), "FLAIR": (b, bh)}[how]
    one = np.arange(a.shape[1]) // (a.shape[1] // REGIONS)
    region = np.concatenate([one, one]) if how == "side" else one
    return x, xh, [np.flatnonzero(region == r) for r in range(REGIONS)]


def squared(x, z):
    return np.maximum((x**2).sum(1)[:, None] + (z**2).sum(1) - 2 * x @ z.T, 0)


def rbf_models(x, xh, blocks):
    n, p = x.shape
    lin, linh = x @ x.T, xh @ x.T
    d = [(squared(x[:, c], x[:, c]), squared(xh[:, c], x[:, c])) for c in blocks]
    mid = [np.median(f[np.triu_indices(n, 1)]) for f, _ in d]
    for w in WIDTHS:
        k, kh = (sum(np.exp(-w * v[i] / m) for v, m in zip(d, mid)) for i in (0, 1))
        size = n * p / (np.trace(k) - k.mean() * n)  # the centred matrix's total, brought to the linear one's
        for part in PARTS:
            yield Ridge((1 - part) * lin + part * size * k, (1 - part) * linh + part * size * kh)


def stacked(x, xh, blocks, y):
    n = len(y)
    size = x.shape[1] / len(blocks[0])
    oof, held = np.zeros((REGIONS, *y.shape)), np.zeros((REGIONS, len(xh), y.shape[1]))
    parts = np.array_split(np.random.default_rng([386, 2]).permutation(n), INNER)
    for r, c in enumerate(blocks):
        for h in parts:
            f = np.setdiff1d(np.arange(n), h)
            xf, xo = scaled(x[f][:, c], x[h][:, c])
            oof[r][h] = one_ridge(xf, xo, y[f], size)[0]
        held[r] = one_ridge(x[:, c], xh[:, c], y, size)[0]
    m, mean, out, w = oof.mean(1), y.mean(0), np.zeros((len(xh), y.shape[1])), np.zeros((y.shape[1], REGIONS))
    for j in range(y.shape[1]):
        w[j] = nnls((oof[:, :, j] - m[:, [j]]).T, y[:, j] - mean[j])[0]
        out[:, j] = mean[j] + w[j] @ (held[:, :, j] - mean[j])
    return out, w


def predict(way, how, a_fit, b_fit, a_held, b_held, y, detail=False):
    if way in ("W3", "W4"):
        size = a_fit.shape[1] // REGIONS
        blocks = [np.arange(r * size, r * size + size) for r in range(REGIONS)] if way == "W3" else [np.arange(a_fit.shape[1])]
        f, h = agreeing(a_fit, b_fit, a_held, b_held, how, blocks)
        total = a_fit.shape[1] * (2 if how == "side" else 1)
        out = one_ridge(f, h, y, total / max((f**2).sum() / len(f), 1e-12))
    else:
        x, xh, blocks = joined(a_fit, b_fit, a_held, b_held, how)
        if way == "W0":
            out = one_ridge(x, xh, y)
        elif way == "W1":
            k, kh = (np.array([v[:, c] @ x[:, c].T for c in blocks]) for v in (x, xh))
            out = best_of((Ridge(np.tensordot(w, k, 1), np.tensordot(w, kh, 1)) for w in weight_sets()), y)
        elif way == "W2":
            out = stacked(x, xh, blocks, y)
        else:
            out = best_of(rbf_models(x, xh, blocks), y)
    return out if detail else out[0]
