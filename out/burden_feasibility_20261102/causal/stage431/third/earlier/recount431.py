"""Stage 431, the second program: the main numbers again without score431.py's reader.   usage: python recount431.py O ADNI [early]      early: only three inner readings with penalties chosen on people kept apart, before the bias
Own study means, scaling, products, straight line, curved step, R2 inside the studies, intervals and rules. Shared: people.npz, each person's fold (score425.folds), the draws' seeds and the list of the two kinds of
volumes. Group numbers only; the last line is RECOUNT AGREES or RECOUNT DIFFERS."""
import json
import sys
from pathlib import Path

import numpy as np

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


def errors(lam, u, y, penalty, own):
    h = lam / (lam + penalty)
    return (((y - u @ (h[:, None] * (u.T @ y))) / (1 - own - (u * u) @ h)[:, None]) ** 2).sum(0)


def apart(inner, y, penalties, where):
    """Every volume's penalty, chosen on people kept apart: five parts of the fitting people, study means learned without them."""
    part, total = np.random.default_rng(431).permutation(len(y)) % 5, 0
    for j in range(5):
        a, b = np.flatnonzero(part != j), np.flatnonzero(part == j)
        means = where[a] / where[a].sum(0)  # (people, studies): each study's mean over a
        c = np.eye(len(y))[a] - where[a] @ means.T @ np.eye(len(y))[a]
        d = np.eye(len(y))[b] - where[b] @ means.T @ np.eye(len(y))[a]
        lam, u = np.linalg.eigh(c @ inner @ c.T)
        lam, across = np.maximum(lam, 0), d @ inner @ c.T @ u
        proj, goal = u.T @ (c @ y), d @ y
        total = total + np.array([((goal - across @ (proj / (lam + q)[:, None])) ** 2).sum(0) for q in penalties])
    return np.asarray(penalties)[total.argmin(0)]


def guess(gram, size, fit, out, y, penalties, way):
    """Straight line, then a Gaussian kernel on what it leaves; every volume chooses by its left-out error."""
    inner, across, diag = gram[np.ix_(fit, fit)], gram[np.ix_(out, fit)], np.diag(gram)
    lam, u = np.linalg.eigh(inner)
    lam = np.where(lam > lam[-1] * 1e-10, lam, 0)
    mean = y.mean(0)
    z = y - mean
    where = (study[fit][:, None] == np.unique(study)).astype(float)
    if way == "apart":
        a = apart(inner, z, penalties, where)
    else:
        a = np.asarray(penalties)[np.array([errors(lam, u, z, q, where @ (1 / where.sum(0))) for q in penalties]).argmin(0)]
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
    best = np.array(err).argmin(0)
    return first + np.stack(fits)[best, :, np.arange(len(best))].T


def reading(form, net, way="left out"):
    with np.load(O / f"layers/{net}.npz") as d:
        place = {r: i for i, r in enumerate(d["rows"])}
        x = d[form][:, [place[r] for r in p.rows]]
    seen, pred = np.zeros(p.y.shape), np.zeros(p.y.shape)
    for fit, out in folds:
        gram, size = 0, 0
        for v in (0, 1):
            z = centred(x[v], fit)
            sd = z[fit].std(0)
            if form == "code":
                z = z / sd
                gram, size = gram + z @ z.T, size + z.shape[1]
            else:
                z = np.clip(z[:, sd > 1e-6] / sd[sd > 1e-6], -20, 20)
                z = z - z[fit].mean(0)
                z = centred(np.clip(z / z[fit].std(0), -20, 20), fit)  # the cuts bring back a little of each study's mean
                gram, size = gram + z @ z.T * 512 / z.shape[1], size + 512
        t, h = centred(p.y, fit), centred(p.head[:, None], fit)
        t = t - h @ (h[fit].T @ t[fit] / (h[fit] ** 2).sum())
        t = t / t[fit].std(0)
        pred[out], seen[out] = guess(gram, size, fit, out, t[fit], 10.0 ** np.arange(-7, 5.01, .5), way), t[out]
    total = sum(((seen[g] - seen[g].mean(0)) ** 2).sum(0) for g in groups)
    r2 = 1 - ((seen - pred) ** 2).sum(0) / total
    return sum(r2[p.kind == k].mean() for k in S.GROUPS) / 2


if sys.argv[3:] == ["early"]:
    far = 0
    for k in "cau":
        with np.load(O / f"parts/p8_{k}42.npz") as d:
            first = sum(d["all"][0][p.kind == g].mean() for g in S.GROUPS) / 2
        far = max(far, abs(first - reading("p8", f"{k}42", "apart")))
    print(f"EARLY {'PASSES' if far < .015 else 'FAILS'}: largest distance to penalties chosen on people kept apart {far:.4f}")
    sys.exit()
res = json.loads((O / "result.json").read_text())
sets = [("p8", "c"), ("p8", "a"), ("p8", "u"), ("code", "c"), ("code", "a")]
new = {f"{f}_{k}": [reading(f, f"{k}{s}") for s in SEEDS] for f, k in sets}
with np.load(O / "draws.npz") as d:
    draws = {k: d[k] for k in new}
far = max(abs(new[k][i] - draws[k][i, 0]) for k in new for i in range(3))
pick, off, got = np.random.default_rng([406, 3]).integers(0, 3, (S.DRAWS, 3)), 0.0, {}
gap = {"inside, contrastive minus autoencoder": draws["p8_c"] - draws["p8_a"], "inside, contrastive minus untrained": draws["p8_c"] - draws["p8_u"], "codes, contrastive minus autoencoder": draws["code_c"] - draws["code_a"]}
gap["lead inside minus lead of the codes"] = gap["inside, contrastive minus autoencoder"] - gap["codes, contrastive minus autoencoder"]
for name, x in gap.items():
    again = [np.mean([x[c, i + 1] for c in pick[i]]) for i in range(S.DRAWS)]
    got[name] = [x[:, 0].mean(), np.percentile(again, 2.5), np.percentile(again, 97.5)]
    off = max(off, float(np.abs(np.array(got[name]) - res["gaps"][name]).max()))
a, u, _, d = gap
wins = lambda k: got[k][0] >= .03 and got[k][1] > 0 and (gap[k][:, 0] > 0).all()
one = wins(a) and wins(u)
words = ["HOLDS" if one else "NOT CONFIRMED", "HOLDS" if one and got[d][0] > 0 and got[d][1] > 0 else "NOT CONFIRMED"]
for k, x in new.items():
    print(f"read {k}: {np.mean(x):.4f} (" + ", ".join(f"{q:.4f}" for q in x) + ")")
print(f"rules: {words}; largest distance to the first program: readings {far:.1e}, gaps and intervals {off:.1e}")
other = {k: [reading(k[:-2], f"{k[-1]}{s}", "apart") for s in SEEDS] for k in new}
wide = max(abs(other[k][i] - new[k][i]) for k in new for i in range(3))
for k, x in other.items():
    print(f"read {k}, penalty chosen on people kept apart: {np.mean(x):.4f} (" + ", ".join(f"{q:.4f}" for q in x) + ")")
for one_, two_ in (("p8_c", "p8_a"), ("p8_c", "p8_u"), ("code_c", "code_a")):
    d = np.array(other[one_]) - other[two_]
    print(f"{one_} minus {two_}, chosen on people kept apart: {d.mean():+.4f}; pairs " + " ".join(f"{q:+.4f}" for q in d))
print(f"largest distance between the two ways to choose: {wide:.4f}")
print("RECOUNT AGREES" if wide < .015 and far < 5e-4 and off < 1e-9 and words == list(res["answers"].values()) else "RECOUNT DIFFERS")
