"""Stage 224's noise check: the split's null and power at n = 1,019, one box (no choice among 256).

Two 32-unit codes g1 (T1 view) and g2 (FLAIR view) are non-linear functions of a shared anatomy s (8 dims). The
target's own part is a linear function of s plus noise (R² about .10 from s). Each code is split, label-free and
cross-fitted (5 folds), into the part the other code predicts (kernel ridge) and the remainder; the remainders are read
(cross-fitted kernel ridge) and compared, paired, with 1,000 subject resamples. Rule: the T1 remainder reads at least
.02 more, with the interval above zero.

Cases:
  null    both codes see s through the same noise (the theory's case): the remainders should read alike;
  blurry  the FLAIR code sees s through more noise (stage 223's deep-grey case);
  t1only  equal noise, but the T1 code also carries a T1-only variable that the target shares (the leak case).
Also printed: the full codes' read gap, which stage 223 measured (+.042 to +.048 on DGM).

    python noise224.py [REPEATS]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

N, DS, UNITS, FOLDS, INNER, RESAMPLES = 1019, 8, 32, 5, 3, 1000
ALPHAS = (1e-2, 1e-1, 1.0, 10.0)


def rbf(a, b, gamma):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(d, 0))


def krr_fit_predict(xtr, ytr, xte, gamma, alpha_grid, rng):
    """Kernel ridge with alpha chosen by inner 3-fold CV (mean R² over outputs); returns test predictions."""
    k = rbf(xtr, xtr, gamma)
    idx = rng.permutation(len(xtr)) % INNER
    score = np.zeros(len(alpha_grid))
    for f in range(INNER):
        tr, te = idx != f, idx == f
        w, v = np.linalg.eigh(k[np.ix_(tr, tr)])
        mu = ytr[tr].mean(0)
        proj = v.T @ (ytr[tr] - mu)
        kte = k[np.ix_(te, tr)] @ v
        for j, a in enumerate(alpha_grid):
            p = kte @ (proj / (w + a)[:, None]) + mu
            score[j] += 1 - ((ytr[te] - p) ** 2).sum(0).mean() / ((ytr[te] - ytr[te].mean(0)) ** 2).sum(0).mean()
    a = alpha_grid[int(np.argmax(score))]
    mu = ytr.mean(0)
    coef = np.linalg.solve(k + a * np.eye(len(k)), ytr - mu)
    return rbf(xte, xtr, gamma) @ coef + mu


def standard(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def crossfit(x, y, folds, rng):
    x = standard(x)
    gamma = 1.0 / x.shape[1]
    out = np.zeros_like(y, dtype=float)
    for f in range(FOLDS):
        tr, te = folds != f, folds == f
        out[te] = krr_fit_predict(x[tr], y[tr], x[te], gamma, ALPHAS, rng)
    return out


def r2(t, p, idx=None):
    if idx is not None:
        t, p = t[idx], p[idx]
    return 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()


def paired(t, pa, pb, rng):
    d = r2(t, pa) - r2(t, pb)
    boots = [r2(t, pa, i) - r2(t, pb, i) for i in (rng.integers(0, len(t), len(t)) for _ in range(RESAMPLES))]
    return d, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def one(args):
    case, seed = args
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((N, DS))
    extra = rng.standard_normal((N, 2))
    noise1, noise2 = (0.3, 0.3) if case != "blurry" else (0.3, 1.0)
    a1, a2 = rng.standard_normal((DS, UNITS)) / np.sqrt(DS), rng.standard_normal((DS, UNITS)) / np.sqrt(DS)
    in1 = s + noise1 * rng.standard_normal((N, DS))
    in2 = s + noise2 * rng.standard_normal((N, DS))
    g1 = np.tanh(in1 @ a1)
    if case == "t1only":
        g1 = np.concatenate([g1[:, :28], np.tanh(extra @ rng.standard_normal((2, 4)))], 1)
    g2 = np.tanh(in2 @ a2)
    w = rng.standard_normal(DS)
    lin = s @ w / np.linalg.norm(w)
    if case == "t1only":
        lin = lin + 0.6 * extra[:, 0]
    t = lin + 3.0 * rng.standard_normal(N) * np.sqrt(1.0 + (0.36 if case == "t1only" else 0))
    folds = rng.permutation(N) % FOLDS
    r1 = g1 - crossfit(g2, g1, folds, rng)
    r2_ = g2 - crossfit(g1, g2, folds, rng)
    t2 = t[:, None]
    reads = {k: crossfit(v, t2, folds, rng)[:, 0] for k, v in (("g1", g1), ("g2", g2), ("r1", r1), ("r2", r2_))}
    rem = paired(t, reads["r1"], reads["r2"], rng)
    full = r2(t, reads["g1"]) - r2(t, reads["g2"])
    return case, rem, full, r2(t, reads["g1"]), r2(t, reads["r1"]), r2(t, reads["r2"])


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    jobs = [(c, 2240 + 1000 * i + r) for i, c in enumerate(("null", "blurry", "t1only")) for r in range(reps)]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, jobs))
    for c in ("null", "blurry", "t1only"):
        rs = [x for x in res if x[0] == c]
        above = np.mean([d >= 0.02 and lo > 0 for _, (d, lo, hi), *_ in rs])
        below = np.mean([d <= -0.02 and hi < 0 for _, (d, lo, hi), *_ in rs])
        width = np.median([hi - lo for _, (d, lo, hi), *_ in rs])
        print(f"{c:7s} n={len(rs)}: remainder gap {np.mean([x[1][0] for x in rs]):+.3f}, rule 'above' {above:.2f}, "
              f"'below' {below:.2f}, interval width {width:.3f}; full-code gap {np.mean([x[2] for x in rs]):+.3f}; "
              f"g1 {np.mean([x[3] for x in rs]):.3f}, r1 {np.mean([x[4] for x in rs]):.3f}, "
              f"r2 {np.mean([x[5] for x in rs]):.3f}")
