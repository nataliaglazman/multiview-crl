"""Direct Gaussian kernel ridge with a free intercept, tuned inside each outer fold."""

import numpy as np
from scipy.spatial.distance import cdist

GAMMAS = 2.0 ** np.arange(-5, 4)
ALPHAS = np.logspace(-3, 5, 17) / 512


def inputs(train, held):
    """Use the encoder training bank as a fixed reference for each view."""
    train = np.asarray(train, dtype=np.float64)
    x = np.vstack((train, held))
    z = (x - train.mean(0)) / (train.std(0, ddof=1) + 1e-6)
    r = np.linalg.norm(z, axis=1, keepdims=True)
    if not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Nonfinite or zero radius")
    u = z / r
    if not np.allclose(np.linalg.norm(u, axis=1), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Expected unit directions")
    if not np.allclose(u * r, z, atol=1e-12, rtol=1e-12):
        raise ValueError("Direction times magnitude did not recover standardised code")
    return {"raw": x, "direction": u, "magnitude": r}


def kernels(d_fit, d_test, gamma):
    k, kt = np.exp(-gamma * d_fit), np.exp(-gamma * d_test)
    means = k.mean(0)
    k -= means
    k -= k.mean(1, keepdims=True)
    kt -= means
    kt -= kt.mean(1, keepdims=True)
    scale = k.trace() / len(k)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Degenerate fitting kernel")
    return k / scale, kt / scale


def fit(x, xt, y, gammas=GAMMAS, alphas=ALPHAS):
    """Select per-target settings by exact leave-one-out error at fixed input/kernel scales."""
    scale = x.std(0) + 1e-12
    mean = x.mean(0)
    x, xt = (x - mean) / scale, (xt - mean) / scale
    d_fit = cdist(x, x, "sqeuclidean") / x.shape[1]
    d_test = cdist(xt, x, "sqeuclidean") / x.shape[1]
    yc = y - y.mean(0)
    scores = np.full(y.shape[1], np.inf)
    pred = np.empty((len(xt), y.shape[1]))
    picks = np.full((2, y.shape[1]), -1, dtype=int)
    for gi, g in enumerate(gammas):
        k, kt = kernels(d_fit, d_test, g)
        lam, vec = np.linalg.eigh(k)
        lam = np.maximum(lam, 0)
        proj = vec.T @ yc
        shrink = lam[:, None] / (lam[:, None] + alphas)
        # Hat matrix = intercept (1/n) plus the centred kernel smoother.
        denom = (1 - 1 / len(y)) - (vec**2) @ shrink
        if np.any(denom <= 0):
            raise ValueError("Unsafe leave-one-out denominator")
        errors = []
        for j in range(len(alphas)):
            residual = yc - vec @ (proj * shrink[:, j : j + 1])
            errors.append(np.sum((residual / denom[:, j : j + 1]) ** 2, axis=0))
        errors = np.stack(errors)
        idx = errors.argmin(0)
        best = errors[idx, np.arange(len(idx))]
        take = best < scores
        if take.any():
            scores[take] = best[take]
            picks[0, take], picks[1, take] = gi, idx[take]
            coeff = proj[:, take] / (lam[:, None] + alphas[idx[take]])
            pred[:, take] = kt @ (vec @ coeff)
    if (picks < 0).any() or not np.isfinite(pred).all():
        raise ValueError("Invalid kernel fit")
    return pred + y.mean(0), picks, scores


def predict(x, y, folds, gammas=GAMMAS, alphas=ALPHAS):
    out = np.empty_like(y, dtype=np.float64)
    picks = []
    for test in folds:
        train = np.setdiff1d(np.arange(len(y)), test)
        out[test], choice, _ = fit(x[train], x[test], y[train], gammas, alphas)
        picks.append(choice)
    return out, np.stack(picks)
