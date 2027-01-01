"""Stage 432, the second program: the rule's numbers again without read432.py's reader.   usage: python recount432.py O ADNI
Second version (29 Dec): the means are taken out again after the far values are cut, as the left-out errors assume.
Own scaling, products, straight line, curved step, R2, group means, intervals, rule. Shared: people.npz, each person's fold and the resamples of people (stages 384 and 304), the names of the measures' kinds.
Group numbers only; the last line is RECOUNT AGREES or RECOUNT DIFFERS."""
import json
import sys
from pathlib import Path

import numpy as np

import bias304 as F
import read384 as Q
from joblib import Parallel, delayed

O, SEEDS = Path(sys.argv[1]), (42, 1, 2)
p = Q.people_of(O, "all")
y = (p.y[:, :253] - p.y[:, :253].mean(0)) / p.y[:, :253].std(0)
people = F.weights(int(p.held.sum()), p.seed)
kinds = [Q.groups()[n] > 0 for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]


def errors(lam, u, z, penalty, own):
    h = lam / (lam + penalty)
    under = 1 - own - (u * u) @ h
    if not under.min() > 0:
        raise RuntimeError(f"ASSERT DENOMINATOR ABOVE 0 fails: {under.min():.1e}")
    return (((z - u @ (h[:, None] * (u.T @ z))) / under[:, None]) ** 2).sum(0)


def guess(gram, size, fit, out, t):
    n, inner, across, diag = len(fit), gram[np.ix_(fit, fit)], gram[np.ix_(out, fit)], np.diag(gram)
    lam, u = np.linalg.eigh(inner)
    lam = np.where(lam > lam[-1] * 1e-10, lam, 0)
    mean, penalties = t.mean(0), 10.0 ** np.arange(-3, 5.01, .5)
    z = t - mean
    a = penalties[np.array([errors(lam, u, z, q, 1 / n) for q in penalties]).argmin(0)]
    coef = u @ np.where(lam[:, None] > 0, (u.T @ z) / (lam[:, None] + a), 0)
    first, rest = mean + across @ coef, z - inner @ coef
    d_in, d_out = np.maximum(diag[fit][:, None] + diag[fit] - 2 * inner, 0), np.maximum(diag[out][:, None] + diag[fit] - 2 * across, 0)
    err, fits = [], []
    for width in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        lam, u = np.linalg.eigh(np.exp(-width / size * d_in))
        lam, k = np.maximum(lam, 0), np.exp(-width / size * d_out)
        for q in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            err.append(errors(lam, u, rest, q, 0))
            fits.append(k @ (u @ ((u.T @ rest) / (lam + q)[:, None])))
    if not np.isfinite(err).all():
        raise RuntimeError("ASSERT ERRORS FINITE fails")
    best = np.array(err).argmin(0)
    return first + np.stack(fits)[best, :, np.arange(len(best))].T


def reading(net):
    """The inside of one network: mean R2 of the four kinds of measures, for everybody once and for each resample."""
    with np.load(O / f"{net}.npz") as d:
        x = d["p8"][:, p.rows].astype(np.float64)
    pred = np.zeros(y.shape)
    for fit, out in p.folds:
        gram = 0
        for v in (0, 1):
            z, sd = x[v] - x[v][fit].mean(0), x[v][fit].std(0)
            z = np.clip(z[:, sd > 1e-6] / sd[sd > 1e-6], -20, 20)
            z = z - z[fit].mean(0)
            z = np.clip(z / z[fit].std(0), -20, 20)
            z = z - z[fit].mean(0)  # last of all: the cuts bring back a little of the mean
            if not np.abs(z[fit].mean(0)).max() < 1e-9:
                raise RuntimeError("ASSERT MEANS GONE fails")
            gram = gram + z @ z.T * 512 / z.shape[1]
        pred[out] = guess(gram, 1024, fit, out, y[fit])
    m, e, n = y[p.held], (y[p.held] - pred[p.held]) ** 2, people.sum(1)[:, None]
    r2 = 1 - people @ e / (people @ m**2 - (people @ m) ** 2 / n)
    return sum(r2[:, k].mean(1) for k in kinds) / 4


if __name__ == "__main__":
    res = json.loads((O / "result.json").read_text())
    nets = [f"{k}{s}" for k in "swvqu" for s in SEEDS]
    read = dict(zip(nets, Parallel(n_jobs=5)(delayed(reading)(n) for n in nets)))
    new = {k: np.stack([read[f"{k}{s}"] for s in SEEDS]) for k in "swvqu"}
    with np.load(O / "draws.npz") as d:
        at = [str(x) for x in d["groups"]].index("253, families alike")
        far = max(float(np.abs(new[k] - d[f"p8_{k}_side"][:, :, at]).max()) for k in new)
    pick = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
    gap = new["s"] - new["w"]
    again = [np.mean([gap[c, i + 1] for c in pick[i]]) for i in range(1000)]
    v = [gap[:, 0].mean(), np.percentile(again, 2.5), np.percentile(again, 97.5)]
    rise = float((new["w"] - new["v"])[:, 0].mean())
    said = "PARTLY"
    if v[2] < .015:
        said = "IT IS THE PAIRS"
    elif v[0] >= .03 and v[1] > 0 and (gap[:, 0] > 0).all():
        said = "IT IS THE MATCHING" + (", after equally long training" if rise >= .01 else "")
    off = float(np.abs(np.array(v) - res["d"]).max())
    for k, x in new.items():
        print(f"inside {k}: {x[:, 0].mean():.4f} (" + ", ".join(f"{q:.4f}" for q in x[:, 0]) + ")")
    print(f"{said}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]; rise {rise:+.4f}; largest distance to the first program: readings {far:.1e}, gap and interval {off:.1e}")
    print("RECOUNT AGREES" if said == res["answer"] and far < 5e-4 and off < 5e-4 else "RECOUNT DIFFERS")
