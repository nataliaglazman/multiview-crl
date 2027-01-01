"""Two-visit check, the second program: the main score again from the networks' numbers, sharing no code with score_visits.py or the older readers (no sklearn, no eigen-tricks: linear solves).

  python recount_visits.py O --jobs J     # O/sealed_second.json, nothing printed but DONE

Reader, written out: every number scaled on the 710 (8 mm layer: flat numbers left out, values held within 20 spreads); a ridge line with an intercept, its penalty from 17 values by leaving one person out;
on what is left a Gaussian kernel (7 widths x 6 penalties, again leaving one out); reading = the sum. Change = later minus earlier; score = the plain correlation with FreeSurfer's change.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sl
from scipy.spatial.distance import cdist


def scaled(x, fit, long):
    if long:
        keep = x[fit].std(axis=0) > 1e-6
        x = x[:, keep]
        x = np.clip((x - x[fit].mean(axis=0)) / x[fit].std(axis=0), -20, 20)
    x = (x - x[fit].mean(axis=0)) / (x[fit].std(axis=0) + 1e-12)
    if long:
        x = np.clip(x, -20, 20)
        if x.shape[1] > 2048:
            x = x * np.sqrt(512 / x.shape[1])  # a long layer counts as 512 numbers
    return x


def left_out(h, y):
    return ((y - h @ y) / (1 - np.diag(h))[:, None])


def reading(x, fit, out, y, count):
    a, b, n = x[fit], x[out], len(fit)
    mean = a.mean(axis=0)
    ka, kb = (a - mean) @ (a - mean).T, (b - mean) @ (a - mean).T
    grid, errors, fits = np.logspace(-3, 5, 17), [], []
    for r in grid:
        inverse = sl.inv(ka + r * np.eye(n))
        errors.append((left_out(1 / n + ka @ inverse, y) ** 2).sum(axis=0))
        fits.append(inverse)
    best, base = np.argmin(errors, axis=0), y.mean(axis=0)
    inside, outside = np.empty_like(y), np.empty((len(out), y.shape[1]))
    for j in range(y.shape[1]):
        c = fits[best[j]] @ (y[:, j] - base[j])
        inside[:, j], outside[:, j] = ka @ c + base[j], kb @ c + base[j]
    rest, da, db = y - inside, cdist(a, a, "sqeuclidean"), cdist(b, a, "sqeuclidean")
    least, extra = np.full(y.shape[1], np.inf), np.zeros_like(outside)
    for g in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        k, kout = np.exp(-g * da / count), np.exp(-g * db / count)
        for p in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            inverse = sl.inv(k + p * np.eye(n))
            e = (left_out(k @ inverse, rest) ** 2).sum(axis=0)
            for j in np.flatnonzero(e < least):
                least[j], extra[:, j] = e[j], kout @ (inverse @ rest[:, j])
    return outside + extra


def one(o, layer, net):
    p = np.load(o / "local/people.npz")
    fit, n, new = np.flatnonzero(p["fit"]), len(p["fit"]), len(p["gap"])
    f = np.load(o / f"feat/{net}.npz")
    parts = [scaled(np.vstack([f[f"{layer}_bank"][v], f[f"{layer}_1"][v], f[f"{layer}_2"][v]]).astype(float), fit, layer == "p8") for v in (0, 1)]
    count = sum(512 if x.shape[1] > 2048 else x.shape[1] for x in parts)
    y = p["y_bank"][fit][:, :4]
    z = reading(np.hstack(parts), fit, np.arange(n, n + 2 * new), (y - y.mean(axis=0)) / y.std(axis=0), count)
    rs = []
    for j in range(4):
        true = p["y2"][:, j] - p["y1"][:, j]
        read = z[new:, j] - z[:new, j]
        back = p["gap"] < 0  # the second scan is the earlier one
        true[back], read[back] = -true[back], -read[back]
        ok = ~np.isnan(true)
        rs.append(np.corrcoef(true[ok], read[ok])[0, 1])
    return float(np.mean(rs))


if __name__ == "__main__":
    from joblib import Parallel, delayed

    import recount_visits as me

    o, jobs = Path(sys.argv[1]), int(sys.argv[3])
    todo = [(layer, k, s) for layer in ("code", "p8") for k in "st" for s in (42, 1, 2)]
    got = Parallel(n_jobs=jobs)(delayed(me.one)(o, layer, f"{k}{s}") for layer, k, s in todo)
    out = {}
    for (layer, k, _), r in zip(todo, got):
        out.setdefault(f"{layer}; {k}", []).append(r)
    (o / "sealed_second.json").write_text(json.dumps(out))
    print("SECOND PROGRAM DONE", flush=True)
