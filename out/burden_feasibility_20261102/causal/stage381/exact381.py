"""Stage 381, a check on the quick look: with 300 numbers taken out by a reader fitted on 630 people, some of what FreeSurfer explains stays behind. Here the straight-line part is taken out exactly:
the people are turned so that 792 minus the number of columns combinations are left, none of which holds any of it. Group results only.   python exact381.py OUT.json INPUT_FLAGS"""
import json
import sys
import time

import numpy as np

import left381 as L


def exact(y, x):
    """y without x's straight-line part, one row per free dimension; and the share of y that x explains, corrected for the number of columns (adjusted R2)."""
    x = np.hstack([np.ones((len(x), 1)), (x - x.mean(0)) / (x.std(0) + 1e-12)])
    u, s, _ = np.linalg.svd(x, full_matrices=True)
    k = int((s > 1e-8 * s[0]).sum())
    e = u[:, k:].T @ y
    return e, float(1 - (e**2).sum() / (len(y) - k) / (((y - y.mean(0)) ** 2).sum() / (len(y) - 1))), k


def both(e, d=512):
    """How much of each scan's part the other scan's part predicts (five folds, ridge), as a share."""
    from sklearn.linear_model import RidgeCV

    r = np.random.default_rng(0).permutation(len(e))
    num = den = 0.0
    for a, b in ((slice(0, d), slice(d, None)), (slice(d, None), slice(0, d))):
        for h in np.array_split(r, 5):
            f = np.setdiff1d(r, h)
            p = RidgeCV(alphas=10.0 ** np.linspace(-3, 5, 17), fit_intercept=False, alpha_per_target=True).fit(e[f][:, a], e[f][:, b]).predict(e[h][:, a])
            num, den = num + ((e[h][:, b] - p) ** 2).sum(), den + (e[h][:, b] ** 2).sum()
    return 1 - num / den


class Loaded(Exception):
    pass


def stop(_):
    raise Loaded


if __name__ == "__main__":
    t0, out = time.time(), {}
    L.get_context = stop  # left381's own loading, then stop before its tests
    try:
        L.main()
    except Loaded:
        pass
    for key, y in sorted(L.G["codes"].items(), key=lambda t: t[0][1]):
        got = {}
        for c, x in L.G["take"].items():
            e, r2, k = exact(y, x)
            got[c] = {"explained": r2, "columns": k, "left and in both scans": (1 - r2) * both(e)}
        e, _, _ = exact(y, np.zeros((len(y), 1)))
        got["nothing"] = {"in both scans": both(e)}
        out[f"{key[0]} run {key[1]}"] = got
        print(L.KINDS[key[0]], key[1], json.dumps({c: {a: round(b, 3) for a, b in v.items()} for c, v in got.items()}), f"{time.time() - t0:.0f} s", flush=True)
    open(sys.argv[1], "w").write(json.dumps(out))
    print("DONE", flush=True)
