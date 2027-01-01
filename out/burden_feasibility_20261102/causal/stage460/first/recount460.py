"""Stage 460, the second program: the main numbers again without score460.py's reader.   usage: python recount460.py O ADNI readings|bias [JOBS]
Own study means, scaling, products, straight line, both ways to choose its penalty, curved step, R2 inside the studies, intervals and words (the functions are stage 431's second program's). Shared: people.npz,
each person's fold (score425.folds), the five parts of people kept apart, the draws' seeds, the list of networks (nets460.py) and of the two kinds of volumes.
Reads again: all eleven networks from both scans, the eleven codes of exchanged people, the six networks of the questions from one scan, and those six with each study read by the other three. bias: only the
differences and intervals of the bias are formed again, the bias itself is not read again. Group numbers only; the last line is RECOUNT AGREES or RECOUNT DIFFERS."""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import nets460 as N
import score425 as S

O, A = Path(sys.argv[1]), Path(sys.argv[2])
p, SEEDS = S.People(O), (42, 1, 2)
study, folds = p.study, p.folds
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


def guess(gram, size, fit, out, y, penalties, ways):
    """{way: predictions}: straight line, then a Gaussian kernel on what it leaves; every volume chooses by its left-out error. The kernels are the same for both ways to choose the line's penalty."""
    inner, across, diag = gram[np.ix_(fit, fit)], gram[np.ix_(out, fit)], np.diag(gram)
    lam, u = np.linalg.eigh(inner)
    lam = np.where(lam > lam[-1] * 1e-10, lam, 0)
    mean = y.mean(0)
    z = y - mean
    where = (study[fit][:, None] == np.unique(study[fit])).astype(float)  # only studies that have fitting people
    first, rest, err, best, pred = {}, {}, {w: [] for w in ways}, {}, {}
    for w in ways:
        if w == "apart":
            a = apart(inner, z, penalties, where)
        else:
            a = np.asarray(penalties)[finite(np.array([errors(lam, u, z, q, where @ (1 / where.sum(0))) for q in penalties])).argmin(0)]
        coef = u @ np.where(lam[:, None] > 0, (u.T @ z) / (lam[:, None] + a), 0)
        first[w], rest[w] = mean + across @ coef, z - inner @ coef
    d_in = np.maximum(diag[fit][:, None] + diag[fit] - 2 * inner, 0)
    d_out = np.maximum(diag[out][:, None] + diag[fit] - 2 * across, 0)
    fits = {w: [] for w in ways}
    for width in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        lam, u = np.linalg.eigh(np.exp(-width / size * d_in))
        lam, k = np.maximum(lam, 0), np.exp(-width / size * d_out) @ u
        for q in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            for w in ways:
                err[w].append(errors(lam, u, rest[w], q, 0))
                fits[w].append(k @ ((u.T @ rest[w]) / (lam + q)[:, None]))
    for w in ways:
        best[w] = finite(np.array(err[w])).argmin(0)
        pred[w] = first[w] + np.stack(fits[w])[best[w], :, np.arange(len(best[w]))].T
    return pred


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


def codes(net):
    """The code of the people of people.npz, found by their rows; 'other': the people of each study exchanged as stage 425 did."""
    net, _, other = net.partition("_")
    with np.load((A / "stage425" if net[0] in N.OLD else O) / f"codes/{net}.npz") as d:
        place = {r: i for i, r in enumerate(d["rows"])}
        at = np.array([place[r] for r in p.rows])
        x = d["code"][:, at]
    if other:
        r = np.random.default_rng([425, 2])
        for g in groups:
            x[:, g] = x[:, r.permutation(g)]
    return x


def reading(net, views):
    """R2 with each of the two ways, and the smallest denominator."""
    lowest[0] = np.inf
    x, seen, pred = codes(net), np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in WAYS}
    for fit, out in folds:
        gram = 0
        for v in views:
            z = centred(x[v], fit)
            z = centred(z / z[fit].std(0), fit)
            gram = gram + z @ z.T
        t = volumes(fit)
        t = t / t[fit].std(0)
        seen[out] = t[out]
        for w, x_ in guess(gram, 512 * len(views), fit, out, t[fit], GRID, WAYS).items():
            pred[w][out] = x_
    return [score(seen, pred[w], groups) for w in WAYS] + [lowest[0]]


def whole(net):
    """Each study read by the other three, its own mean out of itself: (ways, studies)."""
    x, got = codes(net), {w: [] for w in WAYS}
    lowest[0] = np.inf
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
        for w, x_ in guess(gram, 1024, fit, g, t[fit], GRID, WAYS).items():
            pred = np.zeros(t.shape)
            pred[g] = x_
            got[w].append(score(t, pred, [g]))
    return [got[w] for w in WAYS] + [lowest[0]]


def verdict(mean, low, high, pairs):
    if low > 0 and all(x > 0 for x in pairs):
        return "LEAD" if mean >= .015 else "SMALL LEAD"
    if high < 0 and all(x < 0 for x in pairs):
        return "THE AUTOENCODER IS AHEAD: " + ("LEAD" if mean <= -.015 else "SMALL LEAD")
    if low <= 0 <= high and low >= -.015 and high <= .015:
        return "LEVEL"
    return "CAN'T TELL"


def interval(x):
    pick = np.random.default_rng([406, 3]).integers(0, 3, (S.DRAWS, 3))
    again = [np.mean([x[c, i + 1] for c in pick[i]]) for i in range(S.DRAWS)]
    return [x[:, 0].mean(), np.percentile(again, 2.5), np.percentile(again, 97.5)]


def bias():
    said, off, main_ = json.loads((O / "bias.json").read_text()), 0.0, sum((p.kind == k) / (p.kind == k).sum() for k in S.GROUPS) / 2
    for k, v in said["less bias"].items():
        how, q = k.split("; ", 1)
        a, b = ([np.load(O / f"bias/{n}{s}.npz")[how] @ main_ for s in SEEDS] for n in N.QUESTIONS[q])
        mine = interval(np.array(b) - np.array(a))
        off = float(np.maximum(off, np.abs(np.array(mine) - v[:3]).max()))
        print(f"less bias, {k}: {mine[0]:+.4f} [{mine[1]:+.4f}, {mine[2]:+.4f}]")
    print(f"largest distance to the first program {off:.1e}; the bias itself was not read again")
    return off < 1e-9


def main():
    res = json.loads((O / "result.json").read_text())
    use = 0 if res["penalty chosen"]["way"] == "left out" else 1
    six = [k for q in N.QUESTIONS.values() for k in q]
    jobs = {(k, ""): [(f"{k}{s}", (0, 1)) for s in SEEDS] for k in N.ORDER} | {(k, t): [(f"{k}{s}", (v,)) for s in SEEDS] for k in six for v, t in enumerate(("_T1", "_FLAIR"))}
    jobs |= {(k, "_other"): [(f"{k}42_other", (0, 1))] for k in N.ORDER}
    flat = [j for v in jobs.values() for j in v]
    got = dict(zip(flat, Parallel(n_jobs=JOBS)(delayed(reading)(*j) for j in flat)))
    new = {f"{k}{t}": np.array([got[j] for j in v]) for (k, t), v in jobs.items()}
    away = dict(zip([(k, s) for k in six for s in SEEDS], Parallel(n_jobs=JOBS)(delayed(whole)(f"{k}{s}") for k in six for s in SEEDS)))
    with np.load(O / "draws.npz") as d:
        draws = {k: d[k] for k in d.files}
    far = max(float(np.abs(x[:, use] - draws[k][:, 0]).max()) for k, x in new.items() if not k.endswith("_other"))
    said = res["penalty chosen"]["exchanged people read"]
    mixed = {k: float(new[f"{k}_other"][0, use]) for k in N.ORDER}
    far = max(far, max(abs(mixed[k] - said[f"{k}42_other"]) for k in N.ORDER))
    far = max(far, max(abs(away[k, s][use][i] - draws[f"{k}_unseen{q}"][j, 0]) for k in six for j, s in enumerate(SEEDS) for i, q in enumerate(np.unique(study))))
    first = {k: np.array([(np.load(A / f"stage425/parts/{k}{s}.npz")["all"][0][p.kind == S.GROUPS[0]].mean() + np.load(A / f"stage425/parts/{k}{s}.npz")["all"][0][p.kind == S.GROUPS[1]].mean()) / 2 for s in SEEDS]) for k in N.OLD}
    old = max(float(np.abs(new[k][:, 0] - first[k]).max()) for k in N.OLD)
    off, words = 0.0, {}
    usable = all(-.05 <= x <= .01 for x in mixed.values())
    for q, (a, b) in N.QUESTIONS.items():
        v = interval(draws[a] - draws[b])
        pairs = new[a][:, use] - new[b][:, use]
        off = float(np.maximum(off, np.abs(np.array(v) - res["gaps"][q][:3]).max()))
        words[q] = verdict(*v, pairs) if usable else "CAN'T TELL (exchanged people do not read about 0)"
        print(f"{q}: {pairs.mean():+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]; copies " + " ".join(f"{x:+.4f}" for x in pairs) + f"; {words[q]}")
    for k in N.ORDER:
        x = new[k]
        print(f"read {N.NAME[k]}: left out {x[:, 0].mean():.4f} (" + ", ".join(f"{y:.4f}" for y in x[:, 0]) + f"), kept apart {x[:, 1].mean():.4f}; exchanged people {mixed[k]:+.4f}")
    low = min(min(float(x[:, 2].min()) for x in new.values()), min(x[2] for x in away.values()))
    every = "YES" if all(w in ("LEAD", "SMALL LEAD") for w in words.values()) else "NO"
    print(f"in every setting, also in other studies: {every}; smallest denominator {low:.1e}; stage 425's nine readings within {old:.1e}; largest distance to the first program: readings {far:.1e}, gaps and intervals {off:.1e}")
    return far < 5e-4 and old < 1e-3 and off < 1e-9 and words == res["answers"] and every == res["in every setting, also in other studies"] and (use == 1 or low > 0)


if __name__ == "__main__":
    JOBS = int(sys.argv[4]) if sys.argv[4:] else 4
    print("RECOUNT AGREES" if {"readings": main, "bias": bias}[sys.argv[3]]() else "RECOUNT DIFFERS")
