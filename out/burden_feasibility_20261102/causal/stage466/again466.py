"""Stage 466, the second program: the readings of rules 1, 2 and 4 again without read466.py's reader.   python again466.py O ADNI JOBS
Own reading of the code files, scaling, products, shares, straight line, left-out errors, curved step, choice of the shares, R2, intervals and words. Shared: people.npz of ADNI and AMIGO, the folds, the five parts
inside the fitting people, the seeds of the draws, the penalties' grid and the weights of the kinds. The fit is stage 460's second program's. Group numbers only; writes again.json."""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import adni_anchors
import all371 as X
import code_to_code as T
import score260
import score425 as S

O, A, JOBS = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
SEEDS, AFTER = (42, 1, 2), {42: 1, 1: 2, 2: 42}
GRID = np.asarray(score260.GRIDS["wide"]["ridge"], dtype=float)
QUARTERS = {2: [(a / 4, 1 - a / 4) for a in range(5)], 3: [(a / 4, b / 4, (4 - a - b) / 4) for a in range(5) for b in range(5 - a)]}
E = A / "stage330/exports"
WHOLE = lambda s: [A / f"stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{s}_step20000.npz"]
PARCELS = lambda s, n=16: [E / f"adni_n4_192_F{n}_g{i:02d}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}_step20000.npz" for i in range(n)]
ADNI = {**{f"Best{s}": [WHOLE(s), PARCELS(s)] for s in SEEDS}, **{f"Three{s}": [WHOLE(s), PARCELS(s), PARCELS(42, 64)] for s in SEEDS},
        "Copies": [sum((WHOLE(s) for s in SEEDS), []), sum((PARCELS(s) for s in SEEDS), [])]}
AMIGO = {**{f"Best{s}": [f"n{s}", f"r{s}"] for s in SEEDS}, **{f"Two{s}": [f"n{s}", f"n{AFTER[s]}"] for s in SEEDS}, **{f"Par{s}": [f"r{s}", f"r{AFTER[s]}"] for s in SEEDS}}


def finite(x):
    if not np.isfinite(x).all():
        raise RuntimeError("not finite")
    return x


def errors(lam, u, y, penalty, own):
    h = lam / (lam + penalty)
    under = 1 - own - (u * u) @ h
    if not under.min() > 0:
        raise RuntimeError("a denominator is not above 0")
    return (((y - u @ (h[:, None] * (u.T @ y))) / under[:, None]) ** 2).sum(0)


def guess(inner, across, far_in, far_out, y, own):
    """Straight line, then a Gaussian kernel on what it leaves. inner, across: products of numbers whose means over the fitting people are out; far_*: squared distances over the number of columns."""
    lam, u = np.linalg.eigh(inner)
    lam = np.where(lam > lam[-1] * 1e-10, lam, 0)
    mean = y.mean(0)
    z = y - mean
    a = GRID[finite(np.array([errors(lam, u, z, q, own) for q in GRID])).argmin(0)]
    coef = u @ np.where(lam[:, None] > 0, (u.T @ z) / (lam[:, None] + a), 0)
    first, rest, wrong, fits = mean + across @ coef, z - inner @ coef, [], []
    for width in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        lam, u = np.linalg.eigh(np.exp(-width * far_in))
        lam, k = np.maximum(lam, 0), np.exp(-width * far_out) @ u
        for q in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            wrong.append(errors(lam, u, rest, q, 0))
            fits.append(k @ ((u.T @ rest) / (lam + q)[:, None]))
    best = finite(np.array(wrong)).argmin(0)
    return first + np.stack(fits)[best, :, np.arange(len(best))].T


def level(gram, a, b, where):
    """Products with each group's mean over the people `a` taken out: (a, a), (b, a), and squared distances."""
    w = where[a] / where[a].sum(0)
    g = gram[:, a] - (gram[:, a] @ w) @ where[a].T
    g = g - where @ (w.T @ g[a])
    d = np.diag(gram) - 2 * ((gram[:, a] @ w) * where).sum(1) + where @ np.einsum("ij,ij->j", w, gram[np.ix_(a, a)] @ w)  # each person's own product after the same step
    return (g[a] + g[a].T) / 2, g[b], np.maximum(d[a][:, None] + d[a] - 2 * g[a], 0), np.maximum(d[b][:, None] + d[a] - 2 * g[b], 0)


def fifths(fit, fold):
    part = np.random.default_rng([466, fold]).permutation(len(fit)) % 5
    return [(fit[part != j], fit[part == j]) for j in range(5)]


def shared_out(grams, share):
    """grams: (products, columns) of each size."""
    wide = sum(w for _, w in grams)
    return (sum(g for g, _ in grams) if share is None else sum(g * (s * wide / w) for s, (g, w) in zip(share, grams))) / wide * 1.0, wide


def adni_grams(files, rows, fit):
    out = []
    for size in files:
        total, wide = 0, 0
        for f in size:
            with np.load(f) as d:
                x = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1)[:, rows].astype(np.float64)
            for v in x:
                z = (v - v[fit].mean(0)) / v[fit].std(0)
                total, wide = total + z @ z.T, wide + z.shape[1]
        out.append((total, wide))
    return out


def best_shares(inside, kinds):
    at = np.zeros(inside.shape[1], int)
    for w in kinds:
        at[w > 0] = np.argmax(inside @ w)
    return at


def adni_fold(name, f):
    with np.load(O / "local/people.npz") as d:
        rows, y = d["rows"], d["y"]
    m, out = (y - y.mean(0)) / y.std(0), T.fold_list(len(rows))[f]
    fit = np.setdiff1d(np.arange(len(rows)), out)
    grams, one = adni_grams(ADNI[name], rows, fit), np.ones((len(rows), 1))

    def read(share, a, b):
        g, wide = shared_out(grams, share)
        inner, across, near, far = level(g, a, b, one)
        return guess(inner * wide, across * wide, near, far, m[a], 1 / len(a))

    plain, said, inside, kinds = read(None, fit, out), [], [], [X.weights(k) for k in X.FAMILIES]
    for share in QUARTERS[len(grams)]:
        total = wrong = 0
        for a, b in fifths(fit, f):
            wrong, total = wrong + ((m[b] - read(share, a, b)) ** 2).sum(0), total + ((m[b] - m[a].mean(0)) ** 2).sum(0)
        inside.append(1 - wrong / total)
        said.append(read(share, fit, out))
    at = best_shares(np.array(inside), kinds)
    return out, plain, np.stack(said)[at, :, np.arange(m.shape[1])].T


def amigo_fold(name, f):
    p = S.People(A / "stage425")
    fit, out = p.folds[f]
    where, codes = p.where, []
    for net in AMIGO[name]:
        with np.load(A / f"stage425/codes/{net}.npz") as d:
            place = {r: i for i, r in enumerate(d["rows"])}
            codes.append(d["code"][:, np.array([place[r] for r in p.rows])].astype(np.float64))

    def centred(x, a):
        return x - where @ ((where[a] / where[a].sum(0)).T @ x[a])

    def volumes(a):
        t, h = centred(p.y, a), centred(p.head[:, None], a)
        t = t - h @ (h[a].T @ t[a] / (h[a] ** 2).sum())
        return t / t[a].std(0)

    def read(a, b):
        grams = []
        for x in codes:
            total = 0
            for v in x:
                z = centred(v, a)
                z = z / z[a].std(0)
                total = total + z @ z.T
            grams.append((total, 1024))
        g, wide = shared_out(grams, None)
        inner, across, near, far = level(g, a, b, where)
        return guess(inner * wide, across * wide, near, far, volumes(a)[a], (where[a] @ (1 / where[a].sum(0))))

    return out, volumes(fit)[out], read(fit, out)


def adni_r2(folds, which):
    with np.load(O / "local/people.npz") as d:
        y, held, seed = d["y"], d["held"], int(d["seed"])
    m = (y - y.mean(0)) / y.std(0)
    pred = np.zeros(m.shape)
    for f in folds:
        pred[f[0]] = f[which]
    m, pred, n = m[held], pred[held], int(held.sum())
    main, got = sum(X.weights(k) for k in X.FAMILIES) / 4, []
    for i in [np.arange(n), *adni_anchors.boot_indices(n, seed=seed)]:
        got.append((1 - ((m[i] - pred[i]) ** 2).sum(0) / ((m[i] - m[i].mean(0)) ** 2).sum(0)) @ main)
    return np.array(got)


def amigo_r2(folds, which):
    p = S.People(A / "stage425")
    y, pred = np.zeros(p.y.shape), np.zeros(p.y.shape)
    for f in folds:
        y[f[0]], pred[f[0]] = f[1], f[which]
    got = []
    for w in p.weight:
        total = 0
        for k in np.unique(p.study):
            i = p.study == k
            mean = w[i] @ y[i] / max(w[i].sum(), 1)
            total = total + w[i] @ (y[i] - mean) ** 2
        r2 = 1 - w @ (y - pred) ** 2 / total
        got.append(np.mean([r2[p.kind == k].mean() for k in S.GROUPS]))
    return np.array(got)


def three(x, copies):
    """Mean and 95% interval; copies: the three are drawn again too (stage 425)."""
    if copies:
        pick = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
        again = [np.mean([x[c, i + 1] for c in pick[i]]) for i in range(1000)]
    else:
        again = x[:, 1:].mean(0)
    return [float(x[:, 0].mean()), float(np.percentile(again, 2.5)), float(np.percentile(again, 97.5))]


def say(v, each, good, no):
    if v[0] >= .010 and v[1] > 0 and all(x > 0 for x in each):
        return good
    return no if no == "NOT SHOWN" or v[2] < .010 else "CAN'T TELL"


def main():
    todo = [("ADNI", k, f) for k in sorted(ADNI, key=lambda k: -len(ADNI[k])) for f in range(5)] + [("AMIGO", k, f) for k in AMIGO for f in range(5)]
    got = Parallel(n_jobs=JOBS, batch_size=1)(delayed(adni_fold if t[0] == "ADNI" else amigo_fold)(*t[1:]) for t in todo)
    of = lambda where, k: [g for t, g in zip(todo, got) if t[:2] == (where, k)]
    r = {("adni", k, w): adni_r2(of("ADNI", k), i) for k in ADNI for i, w in ((1, "plain"), (2, "kind"))}
    r |= {("amigo", k, w): amigo_r2(of("AMIGO", k), i) for k in AMIGO for i, w in ((2, "plain"),)}
    set_ = lambda where, k, w: np.stack([r[where, f"{k}{s}", w] for s in SEEDS])
    gaps = {"1": set_("adni", "Three", "kind") - r["adni", "Copies", "kind"], "2": set_("adni", "Best", "kind") - set_("adni", "Best", "plain"), "4, two whole-brain copies": set_("amigo", "Best", "plain") - set_("amigo", "Two", "plain"), "4, two parcel copies": set_("amigo", "Best", "plain") - set_("amigo", "Par", "plain")}
    rules = {k: (three(x, k[0] == "4"), x[:, 0].tolist()) for k, x in gaps.items()}
    words = {"1": say(*rules["1"], "A THIRD SIZE ADDS", "NOTHING EXTRA"), "2": say(*rules["2"], "THE MIX HELPS", "NO GAIN WORTH HAVING"), "4": ["NOT SHOWN", "IN PART", "JOINING TWO SIZES HOLDS IN NEW PEOPLE"][[say(*x, "beaten", "NOT SHOWN") for k, x in rules.items() if k[0] == "4"].count("beaten")]}
    first = json.loads((O / "numbers.json").read_text())
    away = {f"{where}; {k}": abs(x - float(r[(where, *k.split("; "))][0])) for where in ("adni", "amigo") for k, x in first[where].items()}
    away |= {f"rule {k}": max(abs(a - b) for a, b in zip([*rules[k][0], *rules[k][1]], [*first["rules"][k][0], *first["rules"][k][1]])) for k in rules}
    worst = max(away, key=away.get)
    out = {"largest distance": float(max(away.values())), "where": worst, "words": words, "words that differ": sum(words[k] != first["words"][k] for k in words), "rules": rules}
    if not np.isfinite(out["largest distance"]):
        raise SystemExit("not finite")
    (O / "again.json").write_text(json.dumps(out, indent=1))
    print(f"AGAIN largest distance {out['largest distance']:.1e} ({worst}), words that differ {out['words that differ']}", flush=True)


if __name__ == "__main__":
    main()
