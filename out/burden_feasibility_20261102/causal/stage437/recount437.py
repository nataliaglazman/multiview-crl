"""Stage 437, the second program: all 15 networks and the exchanged people, inside and codes, both scans, without read437.py's reader.   usage: python recount437.py O ADNI JOBS
Own scaling (the fitting people's means are taken out as the last step), products, straight line and curved step with left-out errors whose denominators are checked, R2, group means, intervals, the rule. Shared: people.npz,
each person's fold and the resamples of people (stages 384 and 304), the names of the measures' kinds. Group numbers only; the last line is RECOUNT AGREES or RECOUNT DIFFERS."""
import json
import sys
from pathlib import Path

import numpy as np

import bias304 as F
import read384 as Q
from joblib import Parallel, delayed

O, SEEDS, KINDS = Path(sys.argv[1]), (42, 1, 2), "nstqu"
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


def reading(form, net):
    """One network's 8 mm layer or code: mean R2 of the four kinds of measures, for everybody once and for each resample."""
    with np.load(O / f"{net}.npz") as d:
        x = d[form][:, p.rows].astype(np.float64)
    if not np.isfinite(x).all():
        raise RuntimeError(f"ASSERT FINITE fails: {form} {net}")
    pred = np.zeros(y.shape)
    for fit, out in p.folds:
        gram = 0
        for v in (0, 1):
            z, sd = x[v] - x[v][fit].mean(0), x[v][fit].std(0)
            if form == "p8":  # stage 384's treatment of very long sets
                z = np.clip(z[:, sd > 1e-6] / sd[sd > 1e-6], -20, 20)
                z = z - z[fit].mean(0)
                z = np.clip(z / z[fit].std(0), -20, 20)
            else:
                z = z / (sd + 1e-12)
            z = z - z[fit].mean(0)  # last of all: the cuts bring back a little of the mean
            if not np.abs(z[fit].mean(0)).max() < 1e-9:
                raise RuntimeError("ASSERT MEANS GONE fails")
            gram = gram + z @ z.T * (512 / z.shape[1])
        pred[out] = guess(gram, 1024, fit, out, y[fit])
    m, e, n = y[p.held], (y[p.held] - pred[p.held]) ** 2, people.sum(1)[:, None]
    r2 = 1 - people @ e / (people @ m**2 - (people @ m) ** 2 / n)
    return sum(r2[:, k].mean(1) for k in kinds) / 4


if __name__ == "__main__":
    res = json.loads((O / "result.json").read_text())
    sets = [(f, f"{k}{s}") for f in ("p8", "code") for k in KINDS for s in SEEDS] + [("p8", "x42"), ("code", "x42")]
    read = dict(zip(sets, Parallel(n_jobs=int(sys.argv[3]))(delayed(reading)(*x) for x in sets)))
    new = {(f, k): np.stack([read[f, f"{k}{s}"] for s in SEEDS]) for f in ("p8", "code") for k in KINDS}
    if not all(np.isfinite(x).all() for x in read.values()):
        raise RuntimeError("ASSERT READINGS FINITE fails")
    with np.load(O / "draws.npz") as d:
        at = [str(x) for x in d["groups"]].index("253, families alike")
        far = max(float(np.abs(x - d[f"{f}_{k}_side"][:, :, at]).max()) for (f, k), x in new.items())
    pick = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
    gap = new["p8", "n"] - new["p8", "t"]
    again = [np.mean([gap[c, i + 1] for c in pick[i]]) for i in range(1000)]
    v = [gap[:, 0].mean(), np.percentile(again, 2.5), np.percentile(again, 97.5)]
    if v[0] >= .03 and v[1] > 0 and (gap[:, 0] > 0).all():
        said = "STILL AHEAD WHEN BOTH ARE TUNED"
    elif v[2] < .03:
        said = "NO CLEAR LEAD INSIDE BETWEEN TUNED NETWORKS"
    else:
        said = "CAN'T TELL"
    off = float(np.abs(np.array(v) - res["d"]).max())
    mixed = [float(read[f, "x42"][0]) for f in ("p8", "code")]
    for (f, k), x in new.items():
        print(f"{f} {k}: {x[:, 0].mean():.4f} (" + ", ".join(f"{q:.4f}" for q in x[:, 0]) + ")")
    print(f"exchanged people: inside {mixed[0]:+.4f}, codes {mixed[1]:+.4f}")
    print(f"{said}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]; largest distance to the first program: readings {far:.1e}, gap and interval {off:.1e}")
    print("RECOUNT AGREES" if said == res["answer"] and far < 5e-4 and off < 5e-4 and all(-.05 <= x <= .01 for x in mixed) else "RECOUNT DIFFERS")
