"""Stage 418, attempt N: the paper's doubly robust estimator with its two penalties chosen by cross-validation instead of fixed at 1. For codes with many numbers beside them."""
import numpy as np

PENALTIES = 10.0 ** np.linspace(0, 4, 7)


def path(x, a, penalties, tol=1e-7):
    """Ridge-penalised logistic fits, the largest penalty first, each started from the last: Newton steps, intercept free. Coefficients (penalties, 1 + columns); sklearn's LogisticRegression(C=1/penalty)."""
    from scipy.linalg import cho_factor, cho_solve

    x, w, out = np.c_[np.ones(len(x)), x], np.zeros(x.shape[1] + 1), np.zeros((len(penalties), x.shape[1] + 1))
    w[0], sign = np.log(a.mean() / (1 - a.mean())), 2 * a - 1

    def value(w, c):
        return np.logaddexp(0, -sign * (x @ w)).sum() + c / 2 * (w[1:] ** 2).sum()

    for g in np.argsort(penalties)[::-1]:
        c, free = penalties[g], np.r_[0.0, np.full(x.shape[1] - 1, penalties[g])]
        for _ in range(50):
            p = 1 / (1 + np.exp(-(x @ w)))
            slope = x.T @ (p - a) + free * w
            if np.abs(slope).max() < tol * len(x):
                break
            r = x * np.sqrt(np.maximum(p * (1 - p), 1e-12))[:, None]
            h = r.T @ r
            h.flat[:: len(w) + 1] += free
            step, size, now = cho_solve(cho_factor(h, check_finite=False), slope, check_finite=False), 1.0, value(w, c)
            while value(w - size * step, c) > now + 1e-12 * abs(now) and size > 1e-4:
                size /= 2
            w = w - size * step
        out[g] = w
    return out


def chosen(s, x, folds, own_scale=3):
    """estimate_ate's features, folds, clipping and score; the logistic penalty chosen on three inner folds of each training fold, each arm's ridge penalty by leave-one-out in it, from 1 to 10,000 in seven steps
    (the paper's is 1). The table columns, each at its own scale, come first in x. Returns estimate minus the true effect, 1."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import StratifiedKFold

    from eval.causal.effect_estimation import _fold_features

    a, y, p, m = s["a"], s["y"], np.empty(len(x)), np.empty((2, len(x)))
    for f, (tr, te) in enumerate(folds):
        u, v = _fold_features(x, tr, te, own_scale, "rbf", f)
        loss = np.zeros(len(PENALTIES))
        for i, o in StratifiedKFold(3, shuffle=True, random_state=0).split(u, a[tr]):
            w = path(u[i], a[tr][i], PENALTIES)
            loss += np.logaddexp(0, -(2 * a[tr][o] - 1) * (w[:, :1] + w[:, 1:] @ u[o].T)).sum(1)
        w = path(u, a[tr], PENALTIES[loss.argmin():])[0]
        p[te] = 1 / (1 + np.exp(-(w[0] + v @ w[1:])))
        for arm in (0, 1):
            on = a[tr] == arm
            m[arm, te] = RidgeCV(alphas=PENALTIES).fit(u[on], y[tr][on]).predict(v)
    p = np.clip(p, .025, .975)
    return float((m[1] - m[0] + np.where(a == 1, (y - m[1]) / p, -(y - m[0]) / (1 - p))).mean() - 1)
