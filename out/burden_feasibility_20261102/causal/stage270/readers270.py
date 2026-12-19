"""Read a fixed set of features. Each prediction uses only the outer fitting fold's labels."""

import numpy as np
from sklearn.linear_model import RidgeCV

import code_to_code as T
import panel_check
import recross as RC
import score260 as W

GRID = W.GRIDS["wide"]
GAMMAS = 2.0 ** np.arange(-5, 4)
WEIGHTS = (1.0, 0.25, 0.5, 0.75)
METHODS = ("original", "linear", "rbf", "joint", "wide")


def centered(k, cross):
    """Center both Gram matrices using training rows only. Scale the mean training diagonal to one."""
    col = k.mean(0)
    train = k - col[None, :] - col[:, None] + col.mean()
    scale = train.trace() / len(k)
    if scale <= 1e-14:
        raise ValueError("No variation in the fitting kernel")
    return train / scale, (cross - cross.mean(1, keepdims=True) - col + col.mean()) / scale


def fit_kernel(k, cross, y, penalties):
    """Ridge with a free intercept. Select penalties per column by exact leave-one-out on this design."""
    eigen, u = np.linalg.eigh(k)
    eigen = np.maximum(eigen, 0)
    mu = y.mean(0)
    yc = y - mu
    proj = u.T @ yc
    shrink = eigen[:, None] / (eigen[:, None] + penalties)
    denom = 1 - 1 / len(y) - (u * u) @ shrink
    if denom.min() <= 0:
        raise ArithmeticError("Nonpositive leave-one-out denominator")
    errors = np.empty((len(penalties), y.shape[1]))
    for j, factors in enumerate(shrink.T):
        residuals = (yc - u @ (factors[:, None] * proj)) / denom[:, j, None]
        errors[j] = np.sum(residuals**2, axis=0)
    best = errors.argmin(0)
    pred = mu + (cross @ u) @ (proj / (eigen[:, None] + penalties[best]))
    return pred, errors[best, np.arange(y.shape[1])], best


def kernels(x, xnew, y):
    """Direct Gaussian and joint kernels, tuned independently on the same data."""
    d = x.shape[1]
    penalties = np.asarray(GRID["ridge"]) / d
    lin, lin_new = centered(x @ x.T, xnew @ x.T)
    scores = {m: np.full(y.shape[1], np.inf) for m in ("rbf", "joint")}
    preds = {m: np.full((len(xnew), y.shape[1]), np.nan) for m in scores}
    settings = {m: np.full((3, y.shape[1]), -1, dtype=int) for m in scores}
    for gi, gamma in enumerate(GAMMAS):
        rbf, rbf_new = centered(panel_check.rbf(x, x, gamma / d), panel_check.rbf(xnew, x, gamma / d))
        for wi, w in enumerate(WEIGHTS):
            method = "rbf" if w == 1 else "joint"
            pred, err, alpha = fit_kernel(w * rbf + (1 - w) * lin,
                                          w * rbf_new + (1 - w) * lin_new, y, penalties)
            take = err < scores[method]
            scores[method][take] = err[take]
            preds[method][:, take] = pred[:, take]
            settings[method][0, take] = gi
            settings[method][1, take] = wi
            settings[method][2, take] = alpha[take]
    choices = {}
    for m, (g, w, a) in settings.items():
        choices[m + "_gamma"] = g
        choices[m + "_alpha"] = a
        if m == "joint":
            choices["joint_mix"] = w - 1
    return preds, choices


def predict(train, test, y):
    x, xnew = T.standardize(train, test)
    original = RC.predict_k(x, xnew, y)["kernel"]
    # Match stage 260's second standardization and the wide first-stage ridge penalties.
    z, znew = panel_check.standardized(x, xnew)
    ridge = RidgeCV(alphas=GRID["ridge"], alpha_per_target=True).fit(z, y)
    kernel = panel_check.LooKernel(x, xnew, gammas=GRID["gammas"], alphas=GRID["alphas"])
    wide, ix, _ = W.kprime_columns(kernel, y, GRID["ridge"])
    pred, settings = kernels(z, znew, y)
    pred.update(original=original, wide=wide, linear=ridge.predict(znew).reshape(len(test), -1))
    settings["linear_alpha"] = W.grid_index(np.broadcast_to(ridge.alpha_, (y.shape[1],)), GRID["ridge"])
    settings["wide_gamma"], settings["wide_alpha"] = np.divmod(ix, len(GRID["alphas"]))
    if any(not np.isfinite(p).all() for p in pred.values()) or any((a < 0).any() for a in settings.values()):
        raise ArithmeticError("A prediction or setting is missing")
    return pred, settings


GRIDS = {"linear_alpha": GRID["ridge"], "wide_gamma": GRID["gammas"], "wide_alpha": GRID["alphas"],
         "rbf_gamma": GAMMAS, "joint_gamma": GAMMAS, "joint_mix": WEIGHTS[1:],
         "rbf_alpha": GRID["ridge"], "joint_alpha": GRID["ridge"]}


def cross_fit(x, y, folds):
    """Five disjoint outer folds, with no label-based tuning on the outer test rows."""
    if not np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y))):
        raise ValueError("Outer folds must partition the rows")
    out = {m: np.empty(y.shape) for m in METHODS}
    choices = {name: [] for name in GRIDS}
    for test in folds:
        train = np.setdiff1d(np.arange(len(y)), test)
        pred, settings = predict(x[train], x[test], y[train])
        for m in METHODS:
            out[m][test] = pred[m]
        for key, s in settings.items():
            choices[key].append(s)
    return out, {k: np.stack(v) for k, v in choices.items()}
