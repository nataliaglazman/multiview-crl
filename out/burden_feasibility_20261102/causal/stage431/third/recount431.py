"""Stage 431, the second program, third version: the main numbers again without score431.py's reader.   usage: python recount431.py O ADNI [older]
Own study means, scaling, products, straight line, curved step, R2 inside the studies, intervals and rules, and both ways to choose the straight line's penalty. Shared: people.npz, each person's fold
(score425.folds), the five parts of people kept apart, the draws' seeds and the list of the two kinds of volumes. older: stage 425's codes, each study read by the other three (needs older.json only).
Group numbers only; the last line is RECOUNT AGREES or RECOUNT DIFFERS."""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import score425 as S

O, A = Path(sys.argv[1]), Path(sys.argv[2])
p, SEEDS = S.People(O), (42, 1, 2)
study, folds, use = p.study, p.folds, None
groups = [np.flatnonzero(study == s) for s in np.unique(study)]


def centred(x, fit):
    x, inside = np.array(x, dtype=np.float64), np.isin(np.arange(len(x)), fit)
    for g in groups:
        x[g] -= x[g[inside[g]]].mean(0)
    return x


lowest = [np.inf]  # the smallest denominator of the left-out formula; it must stay above 0


def errors(lam, u, y, penalty, own):
    h = lam / (lam + penalty)
    under = 1 - own - (u * u) @ h
    lowest[0] = float(np.minimum(lowest[0], under.min()))  # keeps a NaN
    return (((y - u @ (h[:, None] * (u.T @ y))) / under[:, None]) ** 2).sum(0)


def finite(x):
    if not np.isfinite(x).all():
        raise RuntimeError("ASSERT ERRORS FINITE fails")
    return x


def apart(inner, y, penalties, where):
    """Every volume's penalty, chosen on people kept apart: five parts of the fitting people, study means learned without them."""
    part, total = np.random.default_rng([431, len(y)]).permutation(len(y)) % 5, 0
    for j in range(5):
        a, b = np.flatnonzero(part != j), np.flatnonzero(part == j)
        means = where[a] / where[a].sum(0)  # (people, studies): each study's mean over a
        c = np.eye(len(y))[a] - where[a] @ means.T @ np.eye(len(y))[a]
        d = np.eye(len(y))[b] - where[b] @ means.T @ np.eye(len(y))[a]
        lam, u = np.linalg.eigh(c @ inner @ c.T)
        lam, across = np.maximum(lam, 0), d @ inner @ c.T @ u
        proj, goal = u.T @ (c @ y), d @ y
        total = total + np.array([((goal - across @ (proj / (lam + q)[:, None])) ** 2).sum(0) for q in penalties])
    return np.asarray(penalties)[finite(total).argmin(0)]


def guess(gram, size, fit, out, y, penalties, way):
    """Straight line, then a Gaussian kernel on what it leaves; every volume chooses by its left-out error."""
    inner, across, diag = gram[np.ix_(fit, fit)], gram[np.ix_(out, fit)], np.diag(gram)
    lam, u = np.linalg.eigh(inner)
    lam = np.where(lam > lam[-1] * 1e-10, lam, 0)
    mean = y.mean(0)
    z = y - mean
    where = (study[fit][:, None] == np.unique(study[fit])).astype(float)  # only studies that have fitting people
    if way == "apart":
        a = apart(inner, z, penalties, where)
    else:
        a = np.asarray(penalties)[finite(np.array([errors(lam, u, z, q, where @ (1 / where.sum(0))) for q in penalties])).argmin(0)]
    coef = u @ np.where(lam[:, None] > 0, (u.T @ z) / (lam[:, None] + a), 0)
    first, rest = mean + across @ coef, z - inner @ coef
    d_in = np.maximum(diag[fit][:, None] + diag[fit] - 2 * inner, 0)
    d_out = np.maximum(diag[out][:, None] + diag[fit] - 2 * across, 0)
    err, fits = [], []
    for width in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        lam, u = np.linalg.eigh(np.exp(-width / size * d_in))
        lam, k = np.maximum(lam, 0), np.exp(-width / size * d_out)
        for q in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            err.append(errors(lam, u, rest, q, 0))
            fits.append(k @ (u @ ((u.T @ rest) / (lam + q)[:, None])))
    best = finite(np.array(err)).argmin(0)
    return first + np.stack(fits)[best, :, np.arange(len(best))].T


def score(seen, pred, on):
    total = sum(((seen[g] - seen[g].mean(0)) ** 2).sum(0) for g in on)
    rows = np.concatenate(on)
    r2 = 1 - ((seen[rows] - pred[rows]) ** 2).sum(0) / total
    return sum(r2[p.kind == k].mean() for k in S.GROUPS) / 2


def volumes(fit):
    t, h = centred(p.y, fit), centred(p.head[:, None], fit)
    t = t - h @ (h[fit].T @ t[fit] / (h[fit] ** 2).sum())
    return t


WAYS = ("left out", "apart")
GRID = __import__("score260").GRIDS["wide"]["ridge"]  # stage 425's penalties


def reading(form, net, views=(0, 1)):
    """R2 with each of the two ways, and the smallest denominator."""
    lowest[0] = np.inf
    with np.load(O / f"layers/{net}.npz") as d:
        place = {r: i for i, r in enumerate(d["rows"])}
        x = d[form][:, [place[r] for r in p.rows]]
    seen, pred = np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in WAYS}
    for fit, out in folds:
        gram, size = 0, 0
        for v in views:
            z = centred(x[v], fit)
            sd = z[fit].std(0)
            if form == "code":
                z = z / sd
                gram, size = gram + z @ z.T, size + z.shape[1]
            else:
                z = np.clip(z[:, sd > 1e-6] / sd[sd > 1e-6], -20, 20)
                z = z - z[fit].mean(0)
                z = centred(np.clip(z / z[fit].std(0), -20, 20), fit)  # last: the study means, which the cuts bring back a little
                gram, size = gram + z @ z.T * 512 / z.shape[1], size + 512
        t = volumes(fit)
        t = t / t[fit].std(0)
        seen[out] = t[out]
        for w in WAYS:
            pred[w][out] = guess(gram, size, fit, out, t[fit], 10.0 ** np.arange(-7, 5.01, .5), w)
    return [score(seen, pred[w], groups) for w in WAYS] + [lowest[0]]


def whole(code):
    """Stage 425's code; each study read by the other three, its own mean out of itself. {way: [R2 of each study]}, smallest denominator."""
    lowest[0], got = np.inf, {w: [] for w in WAYS}
    with np.load(A / f"stage425/codes/{code}.npz") as d:
        place = {r: i for i, r in enumerate(d["rows"])}
        x = d["code"][:, [place[r] for r in p.rows]]
    for g in groups:
        fit, gram = np.setdiff1d(np.arange(len(study)), g), 0
        for v in (0, 1):
            z = centred(x[v], np.arange(len(study)))
            z = z / z[fit].std(0)
            gram = gram + z @ z.T
        h = p.head - np.array([p.head[study == s].mean() for s in study])
        t = p.y - np.array([p.y[study == s].mean(0) for s in np.unique(study)])[np.searchsorted(np.unique(study), study)]
        t = t - h[:, None] * (h[fit] @ t[fit] / (h[fit] ** 2).sum())
        t = t / t[fit].std(0)
        for w in WAYS:
            pred = np.zeros(t.shape)
            pred[g] = guess(gram, 1024, fit, g, t[fit], GRID, w)
            got[w].append(score(t, pred, [g]))
    return got, lowest[0]


def older():
    said = json.loads((O / "older.json").read_text())
    nets = [f"{k}{s}" for k in "ncar" for s in SEEDS]
    got = dict(zip(nets, Parallel(n_jobs=5)(delayed(whole)(n) for n in nets)))
    low, far = float(np.min([x[1] for x in got.values()])), 0.0
    for w, label in zip(WAYS, ("after", "kept")):
        for i, s in enumerate(np.unique(study)):
            at = f"{S.STUDIES[s]} left out, {int((study != s).sum())} people fit"
            for k in "acr":
                mine = [got[f"n{q}"][0][w][i] - got[f"{k}{q}"][0][w][i] for q in SEEDS]
                first = said["leads"][f"{at}; n minus {k}; {label}"][3]
                far = float(np.maximum(far, np.abs(np.array(mine) - first).max()))
                print(f"{at}; n minus {k}; {label}: {np.mean(mine):+.4f}; pairs " + " ".join(f"{q:+.4f}" for q in mine))
    print(f"largest distance to the first program, any pair: {far:.1e}; smallest denominator {low:.1e}" + ("" if low > 0 else " ASSERT DENOMINATOR ABOVE 0 fails"))
    return far < 5e-4 and low > 0


def readings():
    res = json.loads((O / "result.json").read_text())
    way = res["penalty chosen"]["way"]
    use = 0 if way == "left out" else 1
    sets = [("p8", k, "") for k in "cau"] + [("code", k, "") for k in "ca"] + [(f, k, t) for f, k in (("p8", "c"), ("code", "c"), ("code", "a")) for t in ("_T1", "_FLAIR")]
    jobs = [(f, f"{k}{s}", {"": (0, 1), "_T1": (0,), "_FLAIR": (1,)}[t]) for f, k, t in sets for s in SEEDS]
    all_ = Parallel(n_jobs=5)(delayed(reading)(*j) for j in jobs)
    new = {f"{f}_{k}{t}": np.array(all_[3 * i : 3 * i + 3]) for i, (f, k, t) in enumerate(sets)}
    with np.load(O / "draws.npz") as d:
        draws = {k: d[k] for k in new}
    far = float(np.max([np.abs(new[k][:, use] - draws[k][:, 0]).max() for k in new]))
    pick, off, got = np.random.default_rng([406, 3]).integers(0, 3, (S.DRAWS, 3)), 0.0, {}
    gain = lambda n: draws[n] - (draws[f"{n}_T1"] + draws[f"{n}_FLAIR"]) / 2
    a, u, c, d = "inside, contrastive minus autoencoder", "inside, contrastive minus untrained", "codes, contrastive minus autoencoder", "lead inside minus lead of the codes"
    gap = {a: draws["p8_c"] - draws["p8_a"], u: draws["p8_c"] - draws["p8_u"], c: draws["code_c"] - draws["code_a"]}
    gap[d] = gap[a] - gap[c]
    e, f, g = res["gaps of the two more rules"]
    gap |= {e: gain("code_a") - gain("code_c"), f: gain("p8_c") - gain("code_c"), g: draws["p8_c_T1"] - draws["code_c_T1"] - draws["p8_c_FLAIR"] + draws["code_c_FLAIR"]}
    for name, x in gap.items():
        again = [np.mean([x[c_, i + 1] for c_ in pick[i]]) for i in range(S.DRAWS)]
        got[name] = [x[:, 0].mean(), np.percentile(again, 2.5), np.percentile(again, 97.5)]
        off = float(np.maximum(off, np.abs(np.array(got[name]) - (res["gaps"] | res["gaps of the two more rules"])[name]).max()))
    wins = lambda k: got[k][0] >= .03 and got[k][1] > 0 and (gap[k][:, 0] > 0).all()
    one = wins(a) and wins(u)
    more = [(gap[k][:, 0] >= .015).all() for k in (e, f, g)]
    words = ["HOLDS" if one else "NOT CONFIRMED", "HOLDS" if one and got[d][0] > 0 and got[d][1] > 0 else "NOT CONFIRMED", "HOLDS" if more[0] and more[1] else "FAILS", "HOLDS" if more[2] else "FAILS"]
    theirs = [*res["answers"].values(), *(x.split(" (codes")[0] for x in res["two more rules"].values())]
    if not res["penalty chosen"]["usable"]:
        words = ["CAN'T TELL (exchanged people do not read about 0 either way)"] * 4
    for k, x in new.items():
        print(f"read {k}: left out {x[:, 0].mean():.4f} (" + ", ".join(f"{q:.4f}" for q in x[:, 0]) + f"), kept apart {x[:, 1].mean():.4f} (" + ", ".join(f"{q:.4f}" for q in x[:, 1]) + ")")
    low, wide = float(np.min([x[:, 2].min() for x in new.values()])), float(np.max([np.abs(x[:, 0] - x[:, 1]).max() for x in new.values()]))
    print(f"the two ways to choose are at most {wide:.4f} apart; smallest denominator {low:.1e}" + ("" if low > 0 else " ASSERT DENOMINATOR ABOVE 0 fails"))
    print(f"rules, penalties {way}: {words}; largest distance to the first program: readings {far:.1e}, gaps and intervals {off:.1e}")
    return far < 5e-4 and off < 1e-9 and words == theirs and (use == 1 or (low > 0 and wide < .015))


if __name__ == "__main__":
    print("RECOUNT AGREES" if (older() if sys.argv[3:] == ["older"] else readings()) else "RECOUNT DIFFERS")
