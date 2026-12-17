"""Null and power of a paired R2 difference at n = 1,019 with 1,000 subject resamples (stage 223 planning).

Two out-of-fold predictors of one standardized target: p_k = r_k * y + sqrt(r_k (1 - r_k)) * u_k, so E[R2_k] = r_k;
the noises u_1, u_2 correlate rho (both read the same subjects' anatomy). A comparison "differs" when the observed
difference is at least .02 and its 95% resampling interval lies on the same side of zero (the rule of stages 212-218).
"""

import numpy as np

N, RESAMPLES, DATASETS, BAR = 1019, 1000, 400, 0.02


def r2(y, p):
    return 1.0 - ((y - p) ** 2).sum(-1) / ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1)


def one(rng, r1, r2_, rho):
    y = rng.standard_normal(N)
    z1 = rng.standard_normal(N)
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)
    p1 = r1 * y + np.sqrt(r1 * (1 - r1)) * z1
    p2 = r2_ * y + np.sqrt(r2_ * (1 - r2_)) * z2
    d = r2(y, p1) - r2(y, p2)
    idx = rng.integers(0, N, (RESAMPLES, N))
    ds = r2(y[idx], p1[idx]) - r2(y[idx], p2[idx])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d, (d >= BAR and lo > 0), (d <= -BAR and hi < 0), hi - lo


def run(r1, r2_, rho, seed=223):
    rng = np.random.default_rng(seed)
    out = np.array([one(rng, r1, r2_, rho) for _ in range(DATASETS)], dtype=float)
    return out[:, 0].std(), out[:, 1].mean(), out[:, 2].mean(), out[:, 3].mean()


print(f"n = {N}, {RESAMPLES} resamples, {DATASETS} simulated datasets per row; 'above' = at least {BAR} more with the "
      "interval above zero")
print(f"{'case':38s} {'rho':>4s} {'sd(diff)':>9s} {'above':>6s} {'below':>6s} {'CI width':>9s}")
cases = [("null, both .10", .10, .10), ("null, both .06", .06, .06),
         ("MTL-sized gap (.094 vs .054)", .094, .054), ("half the MTL gap (.094 vs .074)", .094, .074),
         ("DGM-sized gap (.136 vs .058)", .136, .058), ("half the DGM gap (.136 vs .097)", .136, .097)]
for name, a, b in cases:
    for rho in (.3, .6, .9):
        sd, up, down, w = run(a, b, rho)
        print(f"{name:38s} {rho:4.1f} {sd:9.3f} {up:6.2f} {down:6.2f} {w:9.3f}")
