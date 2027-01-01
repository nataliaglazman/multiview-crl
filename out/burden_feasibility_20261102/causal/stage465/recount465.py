"""Stage 465, the second program: the main numbers again without the first program's reader.   usage: python recount465.py O ADNI readings|bias [JOBS]
Own study means, cuts, scaling, products, straight line, both ways to choose its penalty, curved step, R2 inside the studies, intervals and words (the functions are those of the second programs of stages 431 and 463).
Shared: people.npz, each person's fold (score425.folds), the five parts of people kept apart, the draws' seeds, the list of networks and of the two kinds of volumes.
Reads again: the inside and the code of every network from both scans, the inside from one scan, the exchanged people. bias: only its differences and intervals are formed again.
Group numbers only; the last line is RECOUNT AGREES or RECOUNT DIFFERS."""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import netlist as N
import score425 as S

O, A = Path(sys.argv[1]), Path(sys.argv[2])
p = S.People(O)
study, folds = p.study, p.folds
groups = [np.flatnonzero(study == s) for s in np.unique(study)]
WAYS, GRID = ("left out", "apart"), 10.0 ** np.arange(-7, 5.01, .5)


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


def interval(x):
    n = len(x)
    pick = np.random.default_rng([406, n]).integers(0, n, (S.DRAWS, n))
    again = [np.mean([x[c, i + 1] for c in pick[i]]) for i in range(S.DRAWS)]
    return [x[:, 0].mean(), np.percentile(again, 2.5), np.percentile(again, 97.5)]


def numbers(form, net, other):
    """Of the people of people.npz, found by their rows; other: the people of each study exchanged as stage 425 did."""
    path = A / f"stage460/codes/{net}.npz" if form == "code" and net[0] != "z" else O / f"layers/{net}.npz"
    with np.load(path) as d:
        place = {r: i for i, r in enumerate(d["rows"])}
        x = d[form][:, [place[r] for r in p.rows]]
    if other:
        r = np.random.default_rng([425, 2])
        for g in groups:
            x[:, g] = x[:, r.permutation(g)]
    return x


def reading(form, net, views=(0, 1), other=False):
    """R2 with each of the two ways, and the smallest denominator."""
    lowest[0] = np.inf
    x, seen, pred = numbers(form, net, other), np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in WAYS}
    for fit, out in folds:
        gram = 0
        for v in views:
            z = centred(x[v], fit)
            sd = z[fit].std(0)
            if form == "code":
                z = centred(z / sd, fit)
                gram = gram + z @ z.T
            else:
                z = np.clip(z[:, sd > 1e-6] / sd[sd > 1e-6], -20, 20)
                z = z - z[fit].mean(0)
                z = centred(np.clip(z / z[fit].std(0), -20, 20), fit)  # last: the study means, which the cuts bring back a little
                gram = gram + z @ z.T * 512 / z.shape[1]
        t = volumes(fit)
        t = t / t[fit].std(0)
        seen[out] = t[out]
        for w, x_ in guess(gram, 512 * len(views), fit, out, t[fit], GRID, WAYS).items():
            pred[w][out] = x_
    return [score(seen, pred[w], groups) for w in WAYS] + [lowest[0]]


def first(v, pairs):
    if v[1] > 0 and all(x > 0 for x in pairs):
        return "LEAD" if v[0] >= .015 else "SMALL LEAD"
    if v[2] < 0 and all(x < 0 for x in pairs):
        return "THE AUTOENCODER IS AHEAD: " + ("LEAD" if v[0] <= -.015 else "SMALL LEAD")
    return "LEVEL" if v[1] <= 0 <= v[2] and v[1] >= -.015 and v[2] <= .015 else "CAN'T TELL"


def second(v, pairs):
    return "HOLDS: THE CONTRASTIVE CODE SAYS MORE OF WHAT ITS NETWORK SEES" if all(x > 0 for x in pairs) and v[1] > 0 and v[0] >= .015 else "NOT SHOWN"


def bias():
    said, off, main_ = json.loads((O / "bias.json").read_text()), 0.0, sum((p.kind == k) / (p.kind == k).sum() for k in S.GROUPS) / 2
    letter = {v: k for k, v in N.NAME.items()}

    def of(form, k, how):
        return np.array([np.load((O / f"bias/{form}_{k}{s}.npz") if f"{form}_{k}{s}" in said["counted here"] else (A / f"stage460/bias/{k}{s}.npz"))[how] @ main_ for s in N.SEEDS])

    for name, v in said["less bias"].items():
        how, where, who = name.split("; ")
        if where == "inside than code":
            x = of("code", letter[who], how) - of("p8", letter[who], how)
        else:
            one, two = (letter[y] for y in who.split(" than "))
            x = of({"inside": "p8", "code": "code"}[where], two, how) - of({"inside": "p8", "code": "code"}[where], one, how)
        mine = interval(x)
        off = float(np.maximum(off, np.abs(np.array(mine) - v[:3]).max()))
        print(f"less bias, {name}: {mine[0]:+.4f} [{mine[1]:+.4f}, {mine[2]:+.4f}]")
    print(f"largest distance to the first program {off:.1e}; the bias itself was not read again")
    return off < 1e-9


def main():
    res = json.loads((O / "result.json").read_text())
    use, q1, q2 = 0 if res["penalty chosen"]["way"] == "left out" else 1, *res["gaps"]
    said = res["penalty chosen"]["exchanged people read"]
    jobs = {(f, k, t): [(f, f"{k}{s}", v) for s in N.SEEDS] for f, ts in (("p8", ("", "_T1", "_FLAIR")), ("code", ("",))) for k in N.NAME for t, v in zip(ts, ((0, 1), (0,), (1,)))}
    flat = [j for v in jobs.values() for j in v] + [(*n.split("_")[:2], (0, 1), True) for n in said]
    got = dict(zip(flat, Parallel(n_jobs=JOBS)(delayed(reading)(*j) for j in flat)))
    new = {f"{f}_{k}{t}": np.array([got[j] for j in v]) for (f, k, t), v in jobs.items()}
    with np.load(O / "draws.npz") as d:
        draws = {k: d[k] for k in d.files}
    mixed = {n: got[(*n.split("_")[:2], (0, 1), True)] for n in said}
    far = max(max(float(np.abs(x[:, use] - draws[k][:, 0]).max()) for k, x in new.items()), max(abs(mixed[n][use] - said[n]) for n in said))
    inside, code = ({k: draws[f"{f}_{k}"] for k in N.NAME} for f in ("p8", "code"))
    v1, v2 = interval(inside["t"] - inside["u"]), interval(inside["u"] - code["u"] - inside["t"] + code["t"])
    n = {k: x[:, use] for k, x in new.items()}
    c1, c2 = n["p8_t"] - n["p8_u"], n["p8_u"] - n["code_u"] - n["p8_t"] + n["code_t"]
    off = float(max(np.abs(np.array(v1) - res["gaps"][q1][:3]).max(), np.abs(np.array(v2) - res["gaps"][q2][:3]).max()))
    usable = all(-.05 <= x[use] <= .01 for x in mixed.values())
    words = {q1: first(v1, c1), q2: second(v2, c2)} if usable else dict.fromkeys((q1, q2), "CAN'T TELL (exchanged people do not read about 0)")
    for q, c, v in ((q1, c1, v1), (q2, c2, v2)):
        print(f"{q}: {c.mean():+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]; copies " + " ".join(f"{x:+.4f}" for x in c) + f"; {words[q]}")
    for k, x in new.items():
        print(f"read {k}: left out {x[:, 0].mean():.4f} (" + ", ".join(f"{y:.4f}" for y in x[:, 0]) + f"), kept apart {x[:, 1].mean():.4f}")
    low = min(min(float(x[:, 2].min()) for x in new.values()), min(x[2] for x in mixed.values()))
    print("exchanged people read " + " ".join(f"{x[use]:+.4f}" for x in mixed.values()))
    print(f"smallest denominator {low:.1e}; largest distance to the first program: readings {far:.1e}, gaps and intervals {off:.1e}")
    return far < 5e-4 and off < 1e-9 and words == res["answers"] and (use == 1 or low > 0)


if __name__ == "__main__":
    JOBS = int(sys.argv[4]) if sys.argv[4:] else 4
    print("RECOUNT AGREES" if {"readings": main, "bias": bias}[sys.argv[3]]() else "RECOUNT DIFFERS")
