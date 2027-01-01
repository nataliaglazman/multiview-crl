"""The six ways on made-up people with a known answer. No real data.   python test386.py"""
import time

import numpy as np
from sklearn.linear_model import RidgeCV

import ways386 as W

N, FIT, U, Q = 500, 380, 8, 24


def world(kind, seed):
    """a, b: two scans' codes, 16 regions x 8. kind: spread | one region | agree | curved | nothing"""
    r = np.random.default_rng([seed, 9])
    t = r.standard_normal((N, 16, 3))
    own = lambda s: r.standard_normal((N, 16, 3)) * s  # noqa: E731
    mix = lambda t, o: np.concatenate([(np.concatenate([t[:, i], o[:, i]], 1) @ r.standard_normal((6, U))) + .4 * r.standard_normal((N, U)) for i in range(16)], 1)  # noqa: E731
    loud = 3. if kind == "agree" else .3  # what only one scan shows
    a, b = mix(t, own(loud)), mix(t, own(loud))
    if kind in ("one region", "curved"):
        c = r.standard_normal((3, Q))
        f = t[:, 5] @ c
        f = np.sin(2.2 * t[:, 5]) @ c if kind == "curved" else f
    else:
        f = t.reshape(N, -1) @ r.standard_normal((48, Q))
    y = f / f.std(0) + .5 * r.standard_normal((N, Q))
    return a, b, r.standard_normal((N, Q)) if kind == "nothing" else y


def reads(kind, seed, how="side", shuffle=False):
    a, b, y = world(kind, seed)
    if shuffle:
        o = np.random.default_rng(1).permutation(N)
        a, b = a[o], b[o]
    f, h = slice(0, FIT), slice(FIT, N)
    out = {}
    for w in W.WAYS:
        p = W.predict(w, how, a[f], b[f], a[h], b[h], y[f])
        out[w] = float(np.mean(1 - ((y[h] - p) ** 2).sum(0) / ((y[h] - y[h].mean(0)) ** 2).sum(0)))
    return out


if __name__ == "__main__":
    a, b, y = world("spread", 0)
    x, xh = W.scaled(np.hstack([a, b])[:FIT], np.hstack([a, b])[FIT:])
    ref = RidgeCV(alphas=W.RIDGE, alpha_per_target=True).fit(x, y[:FIT])
    mine, pick = W.one_ridge(x, xh, y[:FIT])
    assert np.allclose(np.asarray(W.RIDGE)[pick[:, 1]], ref.alpha_) and np.abs(mine - ref.predict(xh)).max() < 1e-8
    k, kp = W.best_of([W.Ridge(x @ x.T, xh @ x.T)], y[:FIT])
    assert np.abs(k - mine).max() < 1e-8 and (kp == pick).all()
    f = np.setdiff1d(np.arange(FIT), [7])  # leave-one-out errors by hand, one person, one penalty
    m = W.Ridge(x_fit=x, x_held=xh)
    m.errors(y[:FIT])
    byhand = 0
    for i in range(FIT):
        f = np.setdiff1d(np.arange(FIT), [i])
        c = x[f] - x[f].mean(0)
        w = np.linalg.solve(c.T @ c + 10 * np.eye(x.shape[1]), c.T @ (y[f, 0] - y[f, 0].mean()))
        byhand += (y[i, 0] - y[f, 0].mean() - (x[i] - x[f].mean(0)) @ w) ** 2
    at = int(np.argmin(np.abs(np.array(W.RIDGE) - 10)))
    assert abs(m.errors(y[:FIT])[at, 0] / byhand - 1) < 1e-8
    w = W.weight_sets()
    assert w.shape == (249, 16) and np.allclose(w[0], 1) and np.allclose(w.mean(1), 1)
    print("the ridge is scikit-learn's; leave-one-out errors are right; 249 weight sets, the first all equal")
    for how in ("side", "average", "T1"):
        for kind in ("spread", "one region", "agree", "curved", "nothing"):
            t0 = time.time()
            two = [reads(kind, s, how) for s in (1, 2)]
            r = {k: np.mean([v[k] for v in two]) for k in W.WAYS}
            print(f"{how:8s} {kind:11s} " + "  ".join(f"{k} {v:+.3f}" for k, v in r.items()) + f"   ({time.time() - t0:.0f} s)", flush=True)
            if kind == "nothing":
                assert max(r.values()) < .02
            if how == "side":
                assert kind != "one region" or min(r["W1"], r["W2"]) > r["W0"]
                assert kind != "agree" or r["W3"] > r["W0"]
                assert kind != "curved" or r["W5"] > r["W0"] + .02
    r = reads("spread", 1, shuffle=True)
    print("shuffled people", r)
    assert max(r.values()) < .02
    print("TEST PASSES")
