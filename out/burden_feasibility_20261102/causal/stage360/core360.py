"""Stage 360, the method: two groups of people differ in one thing. Does a whole code notice, and does it name the thing? The same steps for simulated scans (sim360.py) and for ADNI (adni360.py).

A code is (people, units). Its units are put on one scale and turned to their main components (no group is used); every trial then does the following.
 whole   Do the groups' codes differ? The difference between the group means, weighed by how much people vary in each direction (a regularised discriminant). How much smoothing is picked by the trial
         itself: the setting that stands out most against shuffled groups. The same pick is made in every shuffle, so the false-alarm rate stays 5%.
 name    Each measure on the list has a LOOK in the code: how the code changes with it, the other measures held, learned in people OUTSIDE the trial. The name is the measure whose look fits the
         difference between the groups best.
 beyond  Is there a difference that the listed measures don't explain? The same test after a straight line on all of them.
 unit    The unit search of arXiv 2510.14073 (its first step): every unit alone, Bonferroni, the largest difference. Its name is the measure that this unit follows most in people outside the trial.
"""
import numpy as np
from scipy import stats

RIDGES = 10.0 ** np.arange(-4.5, -0.9, 0.5)  # smoothing, as a share of the code's whole variance
SHUFFLES, LEVEL, KEEP = 199, 0.05, 128


def scale(x):
    x = np.asarray(x, float)
    s = x.std(0)
    return (x[:, s > 1e-9] - x[:, s > 1e-9].mean(0)) / s[s > 1e-9]


def turn(x, keep=KEEP):
    """(components with their own spread, whole variance, share of it kept) of units put on one scale."""
    x = scale(x)
    lam, v = np.linalg.eigh(x.T @ x / len(x)) if x.shape[1] <= len(x) else (None, None)
    if lam is None:
        g, u = np.linalg.eigh(x @ x.T / len(x))
        lam, y = g[::-1][:keep], u[:, ::-1][:, :keep] * np.sqrt(np.maximum(g[::-1][:keep], 0) * len(x))
    else:
        lam, y = lam[::-1][:keep], x @ v[:, ::-1][:, :keep]
    return y, float(x.shape[1]), float(lam.sum() / x.shape[1])


def draw(rng, own, pool, n, strength=1.0):
    """A made-up trial: n people; who is in group 1 depends on their own part of one thing (about .83 SD between the groups)."""
    k = rng.choice(pool, n, replace=False)
    d = (own[k] - own[k].mean()) / own[k].std()
    return k, (rng.random(n) < 1 / (1 + np.exp(-strength * d))).astype(float)


def shuffled(rng, t):
    """(1 + shuffles, people): each row times a code gives the difference between the group means."""
    rows = np.array([t] + [rng.permutation(t) for _ in range(SHUFFLES)])
    rows = rows - rows.mean(1, keepdims=True)
    return rows / (rows[0] @ rows[0])


def whole(x, labels, total):
    """(chance of groups this far apart, spread of each direction plus the smoothing picked, directions, the difference in them)."""
    x = x - x.mean(0)
    lam, v = np.linalg.eigh(x.T @ x / len(x))
    d = (labels @ x) @ v
    w = 1 / (np.maximum(lam, 0)[:, None] + RIDGES * total)
    q = d**2 @ w
    z = (q - q.mean(0)) / q.std(0)
    best = z.max(1)
    return float((best >= best[0] - 1e-12).mean()), w[:, z[0].argmax()], v, d[0]


def looks(z, x, cov=None):
    """How the code changes with each measure, the others (and cov) held: (measures, components)."""
    a = np.column_stack([z, np.ones(len(z))] + ([] if cov is None else [cov]))
    return np.linalg.lstsq(a, x, rcond=None)[0][: z.shape[1]]


def fits(b, w, v, d):
    """How well each measure's look fits the difference, in units of its own size; the sign says up or down."""
    b = b @ v
    return (b * w) @ d / np.sqrt((b**2 * w).sum(1) + 1e-300)


def without(cov, *arrays):
    """Each array minus its straight line on cov (with an intercept)."""
    q, _ = np.linalg.qr(np.column_stack([np.ones(len(cov)), cov]))
    return [a - q @ (q.T @ a) for a in arrays]


def left_labels(rng, t, cov):
    """As shuffled, for the group label minus its straight line on cov. A shuffled label is no longer free of cov, so it would look smaller in a code that is: each row is scaled by its part free of cov."""
    q, _ = np.linalg.qr(np.column_stack([np.ones(len(cov)), cov]))
    left = t - q @ (q.T @ t)
    rows = np.array([left] + [rng.permutation(left) for _ in range(SHUFFLES)])
    return rows / np.sqrt((rows**2).sum(1, keepdims=True) - ((rows @ q) ** 2).sum(1, keepdims=True)) / np.sqrt(left @ left)


def unit(x, t):
    """The unit search's first pick, or None: (unit)."""
    a, b = x[t == 1], x[t == 0]
    va, vb = a.var(0, ddof=1) / len(a), b.var(0, ddof=1) / len(b)
    gap, v = a.mean(0) - b.mean(0), va + vb
    ok = v > 0
    p = np.ones(len(v))
    p[ok] = 2 * stats.t.sf(np.abs(gap[ok]) / np.sqrt(v[ok]), v[ok] ** 2 / (va[ok] ** 2 / (len(a) - 1) + vb[ok] ** 2 / (len(b) - 1)))
    p = np.where(p <= LEVEL / len(v), np.abs(gap), -1)
    return int(p.argmax()) if p.max() > 0 else None


def cubes(x, labels):
    """Voxel by voxel (here cube by cube): the largest difference against the largest in shuffled groups. x on one scale."""
    x = x - x.mean(0)
    q = np.abs(labels.astype(np.float32) @ (x / np.maximum(x.std(0), 1e-6)).astype(np.float32))
    top = q.max(1)
    return float((top >= top[0]).mean()), int(q[0].argmax())


def follows(z, score):
    """The measure that a single score follows most (straight line on all of them, one scale)."""
    b = np.linalg.lstsq(np.column_stack([z, np.ones(len(z))]), score, rcond=None)[0][: z.shape[1]]
    return int(np.abs(b * z.std(0)).argmax())


def reads(x, y, folds=5, key=360):
    """Share of each column of y that a straight line on the code explains in people left out (smoothing chosen inside)."""
    n, out = len(x), np.zeros_like(y, dtype=float)
    for h in np.array_split(np.random.default_rng(key).permutation(n), folds):
        f = np.setdiff1d(np.arange(n), h)
        m, my = x[f].mean(0), y[f].mean(0)
        u, s, vt = np.linalg.svd(x[f] - m, full_matrices=False)
        c, best = u.T @ (y[f] - my), None
        for r in (s**2).sum() * RIDGES / 3:
            g = s**2 / (s**2 + r)
            loo = (((y[f] - my - u @ (g[:, None] * c)) / (1 - (u**2 @ g) - 1 / len(f))[:, None]) ** 2).mean(0)
            coef = (s / (s**2 + r))[:, None] * c
            if best is None:
                best = [loo, coef]
            else:
                better = loo < best[0]
                best = [np.where(better, loo, best[0]), np.where(better, coef, best[1])]
        out[h] = (x[h] - m) @ (vt.T @ best[1]) + my
    return 1 - ((y - out) ** 2).mean(0) / y.var(0)
