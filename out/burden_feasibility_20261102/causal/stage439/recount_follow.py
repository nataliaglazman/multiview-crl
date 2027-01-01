"""Stage 439's follow-up, the second program: F and ADNI readings of 404 D for the two questions, before and after. recount439.py's own forward pass and F, scikit-learn's ridge and linear fit, directions from the covariance matrix.
  python recount_follow.py"""
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression, Ridge

import recount439 as C


def top(cov, k):
    return np.linalg.eigh(cov)[1][:, ::-1][:, :k]


def readings(x, y, held, new, find):
    """``find(rows left out)`` gives an orthonormal basis (units, k) to take out; learned again in every fold."""
    fit = np.where(~held)[0]
    grid, loss, fold = [10 ** (-3 + k / 2) for k in range(17)], np.zeros((17, y.shape[1])), np.arange(len(fit)) % 10

    def pieces(u, a, *others):
        clean = lambda z: z if u is None else z - np.einsum("ij,kj->ik", np.einsum("ij,jk->ik", z, u), u)
        z = clean(x[a])
        m, s = z.mean(0), z.std(0) + 1e-9
        return (z - m) / s, [(clean(o) - m) / s for o in others]

    for f in range(10):
        a, b = fit[fold != f], fit[fold == f]
        z, (t,) = pieces(find(b), a, x[b])
        for g, r in enumerate(grid):
            loss[g] += ((Ridge(alpha=r * x.shape[1]).fit(z, y[a]).predict(t) - y[b]) ** 2).sum(0)
    z, (h, n) = pieces(find(fit[:0]), fit, x[held], new)
    best = loss.argmin(0)
    p, q = np.zeros((held.sum(), y.shape[1])), np.zeros((len(new), y.shape[1]))
    for g in set(best):
        m = Ridge(alpha=grid[g] * x.shape[1]).fit(z, y[fit][:, best == g])
        p[:, best == g], q[:, best == g] = m.predict(h).reshape(len(h), -1), m.predict(n).reshape(len(n), -1)
    t = y[held]
    return q / p.std(0), float((1 - ((t - p) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)).mean())


def one(seed):
    torch.set_num_threads(2)
    state = torch.load(C.R / f"nets/tunedcon_{seed}.pt", map_location="cpu")["model"]
    p, w = np.load(C.R / "local/people.npz"), dict(np.load(C.R / "follow/people.npz"))
    y, held = p["y"].astype(float), p["held"]
    every, pub = {}, {}
    for v in ("t1", "flair"):
        a, at = C.adni(v)
        every[v] = C.code(state, v, a)
        n = C.volumes(v)
        pub[v] = dict(zip([k[:3] for k in n], C.code(state, v, (np.load(k[3])["x"] for k in n))))
    at = np.array(at)
    moved = C.code(state, "t1", np.load(C.R / "follow/moved_t1.npy", mmap_mode="r"))
    out = {}
    # movement
    x, sd = every["t1"], every["t1"][at[~held]].std(0) + 1e-9
    change = (moved - x[: len(moved)]) / sd

    def mean_change(left):
        gone = set(at[left].tolist())
        m = np.mean([c for i, c in enumerate(change) if i not in gone], axis=0)
        return (m / np.sqrt((m**2).sum()))[:, None]

    keys = sorted(k for k in pub["t1"] if k[0] == "B")
    who = [s for s in sorted({k[1] for k in keys}) if ("B", s, "headmotion2") in pub["t1"] and ("B", s, "standard") in pub["t1"]]
    for name, find in (("before", lambda left: None), ("after", mean_change)):
        q, r2 = readings(x[at] / sd, y, held, np.array([pub["t1"][k] for k in keys]) / sd, find)
        q = dict(zip(keys, q))
        out["movement " + name] = [float(np.sqrt(max(C.square(np.array([q["B", s, "headmotion2"] - q["B", s, "standard"] for s in who])), 0))), r2]
    # scanner
    x = np.hstack([every["t1"], every["flair"]])
    sd = x[at[~held]].std(0) + 1e-9
    z = x / sd
    known = [i for i in range(len(z)) if w["rows"][i] < 1121 and w["dx"][i] > 0 and w["model"][i] and np.isfinite([w["age"][i], w["sex"][i], w["icv"][i]]).all()]

    def scanner_directions(left):
        gone, group = set(at[left].tolist()), defaultdict(list)
        for i in known:
            if i not in gone:
                group[w["model"][i]].append(i)
        group = {k: v for k, v in group.items() if len(v) >= 20}
        use = sorted(sum(group.values(), []))
        f = np.array([[w["age"][i] / 10, w["sex"][i], w["icv"][i] / 1e6, w["dx"][i] == 2, w["dx"][i] == 3] for i in use], float)
        rest = dict(zip(use, z[use] - LinearRegression().fit(f, z[use]).predict(f)))
        m = np.array([np.mean([rest[i] for i in v], axis=0) for v in group.values()])
        m = m - m.mean(0)
        return top(m.T @ m, min(8, len(m) - 1))

    keys = sorted(k for k in pub["t1"] if k[0] == "A" and k in pub["flair"])
    for name, find in (("before", lambda left: None), ("after", scanner_directions)):
        q, r2 = readings(z[at], y, held, np.array([np.hstack([pub["t1"][k], pub["flair"][k]]) for k in keys]) / sd, find)
        q, got = dict(zip(keys, q)), []
        for a, b in combinations(sorted({k[2] for k in keys}), 2):
            d = [q["A", s, b] - q["A", s, a] for s in sorted({k[1] for k in keys}) if ("A", s, a) in q and ("A", s, b) in q]
            if len(d) >= 8:
                got.append(C.square(np.array(d)))
        out["scanner " + name] = [float(np.sqrt(max(np.mean(got), 0))), r2]
    return seed, out


if __name__ == "__main__":
    worst = 0
    for seed, o in Parallel(n_jobs=3)(delayed(one)(s) for s in (42, 1, 2)):
        d = json.loads((C.R / f"follow/tunedcon_{seed}.json").read_text())
        for name, theirs in (("movement before", d["B before"]), ("movement after", d["B M1_1"]), ("scanner before", d["A before"]), ("scanner after", d[f"A S1_{d['A K']}"])):
            gap = max(abs(o[name][0] - theirs["F"][0]), abs(o[name][1] - theirs["r2"]))
            worst = max(worst, gap)
            print(seed, name, "second program F %.4f, ADNI %.4f; largest difference %.1e" % (*o[name], gap))
    print("RECOUNT", "PASSES" if worst < 0.002 else "FAILS", "%.1e" % worst)
