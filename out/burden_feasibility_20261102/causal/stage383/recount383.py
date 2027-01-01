"""Stage 383's recount: the headline numbers by a second program. Own ridge, own joins, own noise, plain loops; from the study it takes only the loader (people, table, code files) and the five folds.
Group results only.   python recount383.py OUT.json FIRST.json --adni DIR --anchors CSV --freesurfer CSV --manifest CSV"""
import argparse
import json

import numpy as np

import hippo383 as Q

PEN = np.logspace(-3, 5, 17)


def ridge(x, y, z):
    """One target: scaled columns, the penalty with the smallest leave-one-out error, all from the kernel matrix."""
    m, s = x.mean(0), x.std(0) + 1e-12
    x, z, c = (x - m) / s, (z - m) / s, y.mean()
    lam, v = np.linalg.eigh(x @ x.T)
    lam, r, best = np.maximum(lam, 0), v.T @ (y - c), None
    for p in PEN:
        g = 1 / (lam + p)
        a = v @ (g * r)
        d = (v**2) @ g - 1 / (len(y) * p)  # the intercept's leverage; x is centred, so the constant is an eigenvector with value 0
        e = ((a / d) ** 2).sum()
        if best is None or e < best[0]:
            best = e, a
    return c + z @ (x.T @ best[1])


def line(x, y, z):
    x, z = np.c_[np.ones(len(x)), x], np.c_[np.ones(len(z)), z]
    return z @ np.linalg.solve(x.T @ x, x.T @ y)


def score(y, p, new):
    y, p = y[new], p[new]
    return 1 - np.mean((y - p) ** 2) / np.var(y)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("first")
    for f in ("--adni", "--anchors", "--freesurfer", "--manifest"):
        a.add_argument(f)
    a = a.parse_args()
    codes, t, sets, new, _ = Q.load(a)
    y, n, first = t[:, 0], len(t), json.loads(open(a.first).read())
    import code_to_code as T

    folds = [(np.setdiff1d(np.arange(n), h), h) for h in T.fold_list(n)]
    rng = np.random.default_rng(12345)  # other inner folds and other noise than the first program
    halves = [np.array_split(rng.permutation(fit), 5) for fit, _ in folds]
    out = {}
    for w, (c, p) in Q.PAIR.items():
        got = {}
        for k in (c, p):
            for s in [s for s in Q.SEEDS if (k, s) in codes]:
                x = codes[k, s]
                read, own, truth, joined = np.zeros(n), np.zeros(n), np.zeros(n), {z: np.zeros(n) for z in sets}
                for (fit, h), parts in zip(folds, halves):
                    r, u = np.zeros(n), np.zeros(n)
                    for q in parts:
                        f = np.setdiff1d(fit, q)
                        r[q], u[q] = ridge(x[f], y[f], x[q]), y[q] - line(sets["Near"][f], y[f], sets["Near"][q])
                    r[h] = read[h] = ridge(x[fit], y[fit], x[h])
                    own[h], truth[h] = ridge(x[fit], u[fit], x[h]), y[h] - line(sets["Near"][fit], y[fit], sets["Near"][h])
                    for z, v in sets.items():
                        d = np.c_[v, r]
                        joined[z][h] = line(d[fit], y[fit], d[h])
                got[k, s] = {"read": score(y, read, new), "own": score(truth, own, new), **{z: score(y, v, new) for z, v in joined.items()}}
        mean = lambda k, what: np.mean([v[what] for (q, _), v in got.items() if q == k])
        # the yardstick, brute force: noise tried until the copies read as well as the code
        yard = {}
        for k in (c, p):
            goal, lo, hi = mean(k, "read"), .05, .9
            z = rng.standard_normal((40, n))

            def copies(level, v=None):
                got_ = []
                for e in z:
                    b, pr = y + e * np.sqrt(np.var(y) * (1 / level - 1)), np.zeros(n)
                    d = b[:, None] if v is None else np.c_[v, b]
                    for fit, h in folds:
                        pr[h] = line(d[fit], y[fit], d[h])
                    got_.append(score(y, pr, new))
                return np.mean(got_)

            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if copies(mid) < goal else (lo, mid)
            yard[k] = {v: copies(mid, sets[v]) for v in sets}
        mine = {"contrastive": mean(c, "read"), "autoencoder": mean(p, "read"), "lead": mean(c, "read") - mean(p, "read"), "own contrastive": mean(c, "own"), "own autoencoder": mean(p, "own"), "own lead": mean(c, "own") - mean(p, "own")}
        for v in sets:
            mine[f"left, {v}"], mine[f"yardstick, {v}"] = mean(c, v) - mean(p, v), yard[c][v] - yard[p][v]
        b = first["widths"][f"{w}; straight; sum"]
        theirs = {**{k: b[k][0] for k in mine if k in b}, **{f"left, {v}": b["after"][v]["left"][0] for v in sets}, **{f"yardstick, {v}": b["after"][v]["yardstick"][0] for v in sets}}
        out[w] = {k: [float(mine[k]), theirs[k]] for k in mine}
        print(f"RECOUNT {w}: " + "; ".join(f"{k} {x:+.3f} ({z:+.3f})" for k, (x, z) in out[w].items()), flush=True)
    far = max(abs(x - z) for v in out.values() for x, z in v.values())
    json.dump({"largest distance": far, "numbers": out}, open(a.out, "w"))
    print(f"RECOUNTED, largest distance {far:.4f}")


if __name__ == "__main__":
    main()
