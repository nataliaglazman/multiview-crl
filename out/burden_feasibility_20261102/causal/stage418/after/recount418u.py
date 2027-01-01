"""Stage 418, the second program (rules: RULES_U.md): the readings and the bias of a code counted again, from the saved code and the table of measures, sharing no program with score418u.py's reader and bias.
Shared on purpose: the table, the five folds, the resamples of people, and stage 384's second reader (recount384.guess), which was itself written apart. The drawn studies follow bias304.py's text, written again."""
import json
import zlib

import numpy as np

STUDIES, LIGHT = 100, .1


def listed():
    import recount384 as C

    return [m["name"] for m in C.LISTED], C.FAMILY


def drawn(m, name):
    r = np.random.default_rng([304, zlib.crc32(name.encode())])
    treated = (r.random((len(m), STUDIES)) < .1 + .8 / (1 + np.exp(-m)[:, None])) * 1.0
    return treated, treated + m[:, None] + r.standard_normal((len(m), STUDIES))


def fold(C, z, a, b, y, d, pairs):
    """Every column with its own settings (recount384.guess, written out to give the settings), and the treatments again with their outcome's settings, both at a tenth of the penalties."""
    gram, cross, size, new = z[a] @ z[a].T, z[b] @ z[a].T, (z[a] ** 2).sum(1), (z[b] ** 2).sum(1)
    t = y[a]
    mean, n = t.mean(0), len(a)
    t = t - mean
    eig, basis = np.linalg.eigh(gram)
    eig = np.clip(eig, 0, None)
    ridge = np.asarray(C.RIDGES)[C.errors(t, basis, eig, C.RIDGES, 1 / n).argmin(0)]
    kernels = []
    for w in C.WIDTHS:
        lam, vec = np.linalg.eigh(np.exp(-w / d * np.maximum(size[:, None] + size[None] - 2 * gram, 0)))
        kernels.append((np.clip(lam, 0, None), vec, np.exp(-w / d * np.maximum(new[:, None] + size[None] - 2 * cross, 0))))

    def say(t, mean, ridge, best, light):
        dual = basis @ ((basis.T @ t) / (eig[:, None] + ridge * light))
        out, rest = mean + cross @ dual, t - gram @ dual
        for s in np.unique(best):
            at, (lam, vec, k) = best == s, kernels[s // len(C.ALPHAS)]
            out[:, at] += k @ (vec @ ((vec.T @ rest[:, at]) / (lam + C.ALPHAS[s % len(C.ALPHAS)] * light)[:, None]))
        return out

    dual = basis @ ((basis.T @ t) / (eig[:, None] + ridge))
    rest = t - gram @ dual
    best = np.concatenate([C.errors(rest, vec, lam, C.ALPHAS, 0.0) for lam, vec, _ in kernels]).argmin(0)
    own = say(t, mean, ridge, best, 1.0)
    first, last = pairs   # columns of the treatments and of their outcomes
    return own, say(t[:, first], mean[first], ridge[last], best[last], LIGHT), say(t[:, last], mean[last], ridge[last], best[last], LIGHT)


def count(adni, file, path):
    import adni_anchors
    import code_to_code
    import recount384 as C
    from threadpoolctl import threadpool_limits

    if path.exists():
        return
    names, family = listed()
    with np.load(adni / "stage384/local/people.npz") as d:
        rows, y, held, seed = d["rows"], d["y"], d["held"].astype(bool), int(d["seed"])
    with np.load(file) as d:
        x = np.concatenate([np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1)[v][rows] for v in (0, 1)], axis=1).astype(np.float64)
    y, q = (y - y.mean(0)) / y.std(0), len(names)
    treated, outcome = (np.hstack(z) for z in zip(*(drawn(y[:, j], names[j]) for j in range(q))))
    guess, light = np.empty((len(y), q + 2 * q * STUDIES), np.float32), np.empty((len(y), 2 * q * STUDIES), np.float32)
    with threadpool_limits(limits=1):
        for b in code_to_code.fold_list(len(y)):
            a = np.setdiff1d(np.arange(len(y)), b)
            z = (x - x[a].mean(0)) / x[a].std(0)
            for part in np.array_split(np.arange(q), 9):
                studies = (part[:, None] * STUDIES + np.arange(STUDIES)).ravel()
                here, s = np.hstack([y[:, part], treated[:, studies], outcome[:, studies]]), len(studies)
                own, one, two = fold(C, z, a, b, here, z.shape[1], (np.arange(s) + len(part), np.arange(s) + len(part) + s))
                guess[np.ix_(b, np.r_[part, q + studies, q + q * STUDIES + studies])] = own
                light[np.ix_(b, np.r_[studies, q * STUDIES + studies])] = np.hstack([one, two])
    n, draws = int(held.sum()), [np.arange(held.sum()), *adni_anchors.boot_indices(int(held.sum()), seed=seed)]
    t = np.array([np.bincount(w, minlength=n) for w in draws], dtype=float)
    fam = lambda v: np.array([v[:, family == k].mean(1) for k in range(4)]).mean(0)
    truth, miss = y[held], (y[held] - guess[held][:, :q]) ** 2
    out = {"whole": fam(1 - (t @ miss) / (t @ truth**2 - (t @ truth) ** 2 / n))}
    cut, everything = q * STUDIES, np.hstack([treated, outcome])[held]
    for key, said in (("usual", guess[held][:, q:]), ("gentler", light[held])):
        rest = everything - said
        slope = (t @ (rest[:, :cut] * rest[:, cut:])) / (t @ rest[:, :cut] ** 2)
        out[key] = fam((slope - 1).reshape(len(t), q, STUDIES).mean(2))
    np.savez(path, **out)
    print(f"AGAIN {path.stem}: {out['whole'][0]:.4f} {out['usual'][0]:.4f} {out['gentler'][0]:.4f}", flush=True)


def compare(O, first):
    """The three pairs: the mean difference, and its middle 95% over draws of people and of pairs (levels_real418.drawn: seeds [418, 3])."""
    got = {f.stem: dict(np.load(f)) for f in (O / "again").glob("*.npz")}
    picks, out, far = np.random.default_rng([418, 3]).integers(0, 3, (1000, 3)), {}, 0.0
    for key, name, sign in (("whole", "whole", 1), ("less bias by", "usual", -1), ("gentler", "gentler", -1)):
        x = np.stack([sign * (got[f"q{s}"][name] - got[f"c{s}"][name]) for s in (42, 1, 2)])
        s = np.array([x[p, i + 1].mean() for i, p in enumerate(picks)])
        v = [float(x[:, 0].mean()), *(float(z) for z in np.percentile(s, [2.5, 97.5]))]
        out[key], far = v, max(far, *(abs(p - q) for p, q in zip(v, first[key])))
    return {"agrees": bool(far <= 1e-3), "largest distance": far, "counted again": out}
