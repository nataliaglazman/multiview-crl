"""Stage 480, the shares counted again (RULES.md, check 4), without check2.py's or share480.py's code: penalised lines solved from the singular values of the codes themselves, the reader from inverses of the
products plus the penalty, words written again from the rules. Shared: the files (load480.py), the seeds of the folds, of the mixed form and of the draws.
  python recount480.py read ADNI O PAIR WAY | compare O"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import inv
from scipy.spatial.distance import cdist

import load480 as F

N, OLD, BACK = F.PEOPLE, F.TRAIN, np.arange(F.TRAIN, F.PEOPLE)


def alike(x, rows):
    return (x - x[rows].mean(0)) / x[rows].std(0)


def alone(r, regions=16):
    """Each region's numbers minus what the fifteen other regions' numbers say about them; everybody is guessed from the four other fifths."""
    left, wide = np.empty_like(r), r.shape[1] // regions
    for held in np.array_split(np.random.default_rng(5).permutation(N), 5):
        fit = np.ones(N, bool)
        fit[held] = False
        n = fit.sum()
        for k in range(regions):
            mine = np.zeros(r.shape[1], bool)
            mine[k * wide:(k + 1) * wide] = True
            a, q = r[:, ~mine], r[:, mine]
            m, s, c = a[fit].mean(0), a[fit].std(0), q[fit].mean(0)
            u, d, vt = np.linalg.svd((a[fit] - m) / s, full_matrices=False)
            t = u.T @ (q[fit] - c)
            rest = ((q[fit] - c) ** 2).sum(0) - (t**2).sum(0)   # what no line reaches
            best, guess = np.full(wide, np.inf), np.empty((len(held), wide))
            for lam in (1, 10, 100, 1000, 1e4, 1e5):
                h = d**2 / (d**2 + lam)
                cost = (rest + (((1 - h)[:, None] * t) ** 2).sum(0)) / (n - h.sum()) ** 2
                on = cost < best
                best[on] = cost[on]
                guess[:, on] = c[on] + ((a[held] - m) / s) @ (vt.T @ ((d / (d**2 + lam))[:, None] * t[:, on]))
            left[np.ix_(held, np.flatnonzero(mine))] = q[held] - guess
    return left


def reader(x, y):
    """A line, then a Gaussian kernel on what the line misses in each left-out person; every column chooses its penalty, or no guess at all. Guesses for the 431."""
    x = alike(x, np.arange(OLD)) / x.shape[1] ** .5
    far = cdist(x, x, "sqeuclidean")
    kernels = x @ x.T, np.exp(-far / np.median(far))
    out = np.empty((len(BACK), y.shape[1]))
    for part in np.array_split(np.random.default_rng(0).permutation(len(BACK)), 5):
        ask, fit = BACK[part], np.setdiff1d(np.arange(N), BACK[part])
        guess = np.repeat(y[fit].mean(0)[None], len(ask), 0)
        t = y[fit] - y[fit].mean(0)
        for k in kernels:
            best, add, left = (t**2).mean(0), np.zeros_like(guess), t.copy()   # no guess: the errors stay
            for lam in 10.0 ** np.arange(-4, 3):
                v = inv(k[np.ix_(fit, fit)] + lam * np.eye(len(fit)), check_finite=False)
                w = v @ t
                miss = w / np.diag(v)[:, None]
                cost = (miss**2).mean(0)
                on = cost < best
                best[on], left[:, on] = cost[on], miss[:, on]
                add[:, on] = k[np.ix_(ask, fit)] @ w[:, on]
            guess, t = guess + add, left
        out[part] = guess
    return out


def mixed_up(x, seed):
    """The same content in another, bent form: stage 388's random map, written again."""
    r, x = np.random.default_rng(seed), alike(x, np.arange(OLD))
    a, b = r.standard_normal((512, 1088)) / 512**.5, r.uniform(-1, 1, 1088)
    return np.tanh(1.5 * (x @ a) + b) @ (r.standard_normal((1088, 512)) / 1088**.5)


def read(adni, O, i, way):
    path = O / f"again/{i}{way}.npz"
    if path.exists():
        return print("COUNTED before")
    path.parent.mkdir(exist_ok=True)
    second = F.code(adni, "regions", (i + 1) % 3)[1 - way]
    y = alone(alike(F.code(adni, "regions", i)[way], BACK))
    seen, out = y[BACK], {}
    out["spread"] = ((seen - seen.mean(0)) ** 2).sum(1)
    for k in ("second", "scrambled", *F.KINDS):
        x = second if k == "second" else mixed_up(second, i) if k == "scrambled" else F.code(adni, k, i)[1 - way]
        out[k] = ((seen - reader(x, y)) ** 2).sum(1)
    new = path.with_name(f".{path.name}")
    np.savez(new, **out)
    new.rename(path)
    print("COUNTED", i, way, flush=True)


def compare(O):
    said = json.loads((O / "result.json").read_text())
    z = {(i, w): dict(np.load(O / f"again/{i}{w}.npz")) for i in range(3) for w in range(2)}
    n = len(BACK)
    who = [np.arange(n), *np.random.default_rng(480).integers(0, n, (1000, n))]
    tells = {k: np.array([[np.mean([1 - z[i, w][k][d].sum() / z[i, w]["spread"][d].sum() for w in range(2)]) for d in who] for i in range(3)]) for k in ("second", "scrambled", *F.KINDS)}
    share = {k: v / tells["second"] for k, v in tells.items()}
    pick, far, words = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3)), 0.0, True
    for k in F.KINDS:
        v = said["codes"][k]
        far = max(far, *np.abs(share[k][:, 0] - v["share"]), *np.abs(np.percentile(share[k][:, 1:], [2.5, 97.5], axis=1).T - np.array(v["interval"])).ravel())
    for where, pairs in (("questions", (("RC 1 mm", "usual 1 mm"), ("LD 2 mm", "usual 2 mm"))), ("described", tuple((k, "usual 2 mm") for k in ("RC 2 mm", "LD after NP", "autoencoder + LD", "LD's own numbers")))):
        for k, base in pairs:
            d = share[k] - share[base]
            again = [np.mean([d[p, i + 1] for p in row]) for i, row in enumerate(pick)]
            mean, low, high = d[:, 0].mean(), *np.percentile(again, [2.5, 97.5])
            one = "RAISES IT" if mean >= .05 and low > 0 and (d[:, 0] > 0).all() else "LOWERS IT" if mean <= -.05 and high < 0 and (d[:, 0] < 0).all() else "NO RISE THAT COUNTS" if high < .05 else "CAN'T TELL"
            below = np.percentile(tells["scrambled"][:, 1:] - tells[k][:, 1:], 2.5, axis=1)
            much = (share[k][:, 0] <= .35).all() and (np.percentile(share[k][:, 1:], 97.5, axis=1) < .40).all() and (below > 0).all()
            two = "STILL LACKS MUCH" if much else "NO SIGN OF IT" if np.median(share[k][:, 0]) >= .75 else "IN BETWEEN"
            v = said[where][k]
            far = max(far, *np.abs(np.array([mean, low, high]) - v["rise"][:3]))
            words &= (one, two) == (v["word 1"], v["word 2"])
            print(f"{k} minus {base}: {mean:+.4f} [{low:+.4f}, {high:+.4f}] -> {one}; {two}")
    print(f"largest distance to the first program {far:.1e}; the same words: {words}")
    print("RECOUNT AGREES" if far <= .005 and words else "RECOUNT DIFFERS")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    compare(Path(rest[0])) if what == "compare" else read(Path(rest[0]), Path(rest[1]), *map(int, rest[2:]))
