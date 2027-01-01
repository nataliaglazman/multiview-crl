"""Stage 411 (NOTES.md): how alike are the inner layers of our whole-brain networks? A description, no pass or fail. From saved products between people; nothing is trained.

  python alike411.py test                      # made-up features: unrelated 0, turned around 1, half shared between; before anything real
  python alike411.py run O --adni A [--jobs J]

Two measures per scan type, features scaled as in the readings (stage 384's first fold):
  CKA, debiased (unbiased HSIC), among the 272 people whom no network was trained on.
  Share predicted: ridge from one set to the other, fitted on the 710 people with measures whom the networks were trained on, penalty by leaving one person out there, scored on the 272:
  1 - squared error / squared distance from the 710's mean, summed over the target's numbers. A set predicting itself is the yardstick (it stays below 1).
"ten out": the ten strongest patterns between people, learned on the 710 from the sum of the whole-brain networks' products at that layer (each counts alike, both scan types) without the two networks compared, are
regressed out of both sets. (Learned from the pair itself, the patterns carry a trace of each set into the other: unrelated remainders then predicted .20 of each other on made-up features.)
Interval over people: CKA, leaving out one of 34 groups of 8 people at a time (jackknife); share predicted, 1,000 resamples of the 272 with the fit held fixed. Group results only.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

SEEDS, VIEWS, TEN, GRID = (42, 1, 2, 3, 4, 5), ("T1", "FLAIR"), 10, np.logspace(-6, 1, 15)


def ucentred(k):
    k = k - np.diag(np.diag(k))
    n = len(k)
    s = k.sum(0) / (n - 2)
    u = k - s[:, None] - s[None] + k.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(u, 0)
    return u


def cka(k, l):
    a, b = ucentred(k), ucentred(l)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def cka_between(k, l, groups):
    full = cka(k, l)
    rest = np.array([cka(k[np.ix_(o, o)], l[np.ix_(o, o)]) for o in (np.setdiff1d(np.arange(len(k)), g) for g in groups)])
    return full, rest


class Set:
    """One set of features: products among all people, centred on the reading people; what a ridge from it needs."""

    def __init__(self, k, tr, te, solve=True):
        c = np.eye(len(k))
        c[:, tr] -= 1 / len(tr)
        k = c @ k @ c.T
        self.k = k / np.trace(k[np.ix_(tr, tr)]) * len(tr)
        self.tr, self.te = tr, te
        if solve:
            s, self.u = np.linalg.eigh(self.k[np.ix_(tr, tr)])
            self.s = np.maximum(s, 0)
            self.across = self.k[np.ix_(te, tr)] @ self.u


def without(k, top, tr):
    """The features with the patterns' scores (everybody's, from the reading people) regressed out."""
    m = np.eye(len(k))
    fit = np.column_stack([np.ones(len(tr)), top[tr]])
    m[:, tr] -= np.column_stack([np.ones(len(k)), top]) @ np.linalg.pinv(fit)
    return m @ k @ m.T


def patterns(k, tr):
    """Scores of the ten strongest patterns of these products for everybody."""
    s, u = np.linalg.eigh(k[np.ix_(tr, tr)])
    s, u = s[::-1][:TEN], u[:, ::-1][:, :TEN]
    return k[:, tr] @ u / s


def predicted(x, y):
    """The share of y's spread in the new people that x predicts; per person (squared error, spread)."""
    tr, te = x.tr, x.te
    ky = y.k[np.ix_(tr, tr)]
    p, uu, best = x.u.T @ ky @ x.u, x.u**2, (np.inf, None)
    for lam in GRID * x.s.max():
        r = lam / (x.s + lam)  # what is left of each direction
        left = np.einsum("ij,ij->i", x.u * r @ p, x.u * r)
        keep = np.clip(uu @ r - 1 / len(tr), 1e-8, None)
        err = (left / keep**2).sum()
        best = min(best, (err, lam), key=lambda t: t[0])
    a = x.across / (x.s + best[1]) @ x.u.T
    kto = y.k[np.ix_(te, tr)]
    whole = np.diag(y.k)[te]
    err = whole - 2 * np.einsum("ij,ij->i", a, kto) + np.einsum("ij,ij->i", a @ ky, a)
    return err, whole, float(best[1] / x.s.max())


def test():
    r = np.random.default_rng(0)
    n, tr, te = 982, np.arange(710), np.arange(710, 982)
    groups = np.array_split(r.permutation(272), 34)
    lin = lambda z, w: z @ r.standard_normal((z.shape[1], w)) / z.shape[1] ** 0.5

    def both(a, b):
        x, y = Set(a @ a.T, tr, te), Set(b @ b.T, tr, te)
        at = np.ix_(te, te)
        e, w, _ = predicted(x, y)
        e2, w2, _ = predicted(y, x)
        return round(cka(x.k[at], y.k[at]), 3), round(1 - e.sum() / w.sum(), 3), round(1 - e2.sum() / w2.sum(), 3)

    z, q = r.standard_normal((n, 40)), np.linalg.qr(r.standard_normal((2000, 2000)))[0]
    wide = 16384
    out = {"unrelated, 16,384 numbers each": both(r.standard_normal((n, wide)), r.standard_normal((n, wide))), "unrelated, low-dimensional signals": both(lin(z, wide), lin(r.standard_normal((n, 40)), wide))}
    a = lin(z, 2000)
    out["turned around"] = both(a, a @ q)
    out["half shared"] = both(lin(z, wide), lin(np.hstack([z[:, :20], r.standard_normal((n, 20))]), wide))
    out["same signals, own noise"] = both(lin(z, wide) + r.standard_normal((n, wide)), lin(z, wide) + r.standard_normal((n, wide)))
    # ten strong shared patterns over unrelated rest: high before, about 0 after
    ten = {}
    for hold in (.7, .9, .95, .99):
        g, z1, z2 = r.standard_normal((n, 10)), r.standard_normal((n, 40)), r.standard_normal((n, 40))
        mix = lambda rest: np.sqrt(hold) * lin(g, 4000) + np.sqrt(1 - hold) * lin(rest, 4000)
        a, b = mix(z1), mix(z2)
        x, y, *others = (Set(v @ v.T, tr, te) for v in (a, b, *(mix(r.standard_normal((n, 40))) for _ in range(6))))
        top, at = patterns(sum(v.k for v in others), tr), np.ix_(te, te)
        x2, y2 = (Set(without(v.k, top, tr), tr, te) for v in (x, y))
        e, w, _ = predicted(x2, y2)
        ten[hold] = (round(cka(x.k[at], y.k[at]), 3), round(cka(x2.k[at], y2.k[at]), 3), round(1 - e.sum() / w.sum(), 3))
        out[f"ten shared patterns holding {hold:.0%} over unrelated rest: CKA before, CKA with ten out, predicted with ten out"] = ten[hold]
    # the ridge against a second way, with the features themselves
    f, g = r.standard_normal((n, 60)) @ np.diag(np.linspace(1, 3, 60)), None
    g = f[:, :30] @ r.standard_normal((30, 25)) + r.standard_normal((n, 25))
    x, y = Set(f @ f.T, tr, te), Set(g @ g.T, tr, te)
    e, w, lam = predicted(x, y)
    fc, gc = f - f[tr].mean(0), g - g[tr].mean(0)
    sf = np.trace(fc[tr] @ fc[tr].T) / len(tr)
    beta = np.linalg.solve(fc[tr].T @ fc[tr] / sf + lam * x.s.max() * np.eye(60), fc[tr].T @ gc[tr] / sf)
    second = 1 - ((gc[te] - fc[te] @ beta) ** 2).sum() / (gc[te] ** 2).sum()
    out["ridge, second way"] = round(1 - e.sum() / w.sum(), 6), round(second, 6)
    # the jackknife covers: half-shared signals, 60 draws of people
    big = r.standard_normal((200000, 40)); m1, m2 = r.standard_normal((40, 80)), np.vstack([r.standard_normal((20, 80)), np.zeros((20, 80))])
    own = lambda idx: (big[idx] @ m1, big[idx] @ m2 + r.standard_normal((len(idx), 80)))
    big_a, big_b = own(np.arange(3000)); truth, hit = cka(big_a @ big_a.T, big_b @ big_b.T), 0
    for i in range(60):
        a, b = own(r.integers(0, 200000, 272))
        v, rest = cka_between(a @ a.T, b @ b.T, groups)
        se = np.sqrt((len(rest) - 1) * rest.var())
        hit += abs(v - truth) < 1.96 * se
    out["interval holds the truth, of 60"] = hit
    for k, v in out.items():
        print(k, v)
    u, u2, t, h = out["unrelated, 16,384 numbers each"], out["unrelated, low-dimensional signals"], out["turned around"], out["half shared"]
    ok = max(map(abs, u)) < .03 and max(map(abs, u2)) < .06 and min(t) > .99 and all(.3 < x < .7 for x in h) and all(v[0] > .8 for v in ten.values()) and all(max(map(abs, ten[q][1:])) < .08 for q in ten) and abs(np.subtract(*out["ridge, second way"])) < 1e-6 and hit >= 50
    print("TEST PASSES" if ok else "TEST FAILS", flush=True)
    raise SystemExit(not ok)


ROWS = {"a. contrastive with autoencoder, same seed": [(f"c{s}", f"a{s}") for s in SEEDS], "   (contrastive with autoencoder, different seeds)": [(f"c{s}", f"a{t}") for s, t in zip(SEEDS, SEEDS[1:] + SEEDS[:1])],
        "b. contrastive with contrastive": [(f"c{s}", f"c{t}") for s, t in combinations(SEEDS, 2)], "b. autoencoder with autoencoder": [(f"a{s}", f"a{t}") for s, t in combinations(SEEDS, 2)],
        "c. contrastive with its own start": [(f"c{s}", f"u{s}") for s in SEEDS], "c. autoencoder with its own start": [(f"a{s}", f"u{s}") for s in SEEDS], "c. start with start": [(f"u{s}", f"u{t}") for s, t in combinations(SEEDS, 2)],
        "e. regions: contrastive with autoencoder, seed 42": [("rc0", "ra")], "e. regions: contrastive with contrastive": [("rc0", "rc1"), ("rc0", "rc2"), ("rc1", "rc2")]}
INSIDE = {"d. T1 with FLAIR, contrastive": [f"c{s}" for s in SEEDS], "d. T1 with FLAIR, autoencoder": [f"a{s}" for s in SEEDS], "d. T1 with FLAIR, untrained": [f"u{s}" for s in SEEDS],
          "e. regions: T1 with FLAIR, contrastive": ["rc0", "rc1", "rc2"], "e. regions: T1 with FLAIR, autoencoder": ["ra"]}
ITSELF = {f"yardstick: {w} predicts itself": [f"{k}{s}" for s in SEEDS] for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained"))}


def summary(cells, groups):
    """cells: per pair and scan type (cka, leave-out ckas, (error, spread) one way, the other way)."""
    v = np.array([c[0] for c in cells])
    rest = np.mean([c[1] for c in cells], axis=0)
    se = float(np.sqrt((len(rest) - 1) * rest.var()))
    out = {"CKA": [float(v.mean()), float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)], "CKA range": [float(v.min()), float(v.max())], "pairs": len(v)}
    draw = np.random.default_rng(411).integers(0, 272, (1000, 272))
    for j, name in ((2, "first predicts second"), (3, "second predicts first")):
        share = np.array([1 - c[j][0].sum() / c[j][1].sum() for c in cells])
        boot = np.mean([1 - c[j][0][draw].sum(1) / c[j][1][draw].sum(1) for c in cells], axis=0)
        out[name] = [float(share.mean()), *(float(q) for q in np.percentile(boot, [2.5, 97.5]))]
        out[name + " range"] = [float(share.min()), float(share.max())]
    return out


def layer(O, A, form, ten):
    """Everything for one layer, with the ten patterns in or out."""
    with np.load(O / "local/people.npz") as d:
        held = d["held"]
    tr, te = np.where(~held)[0], np.where(held)[0]
    assert (len(tr), len(te)) == (710, 272)
    groups = np.array_split(np.random.default_rng(411).permutation(272), 34)
    where = {**{f"{k}{s}": A / f"stage406/bias_run/local/gram_{form}_{k}{s}.npz" for k in "ca" for s in SEEDS}, **{f"u{s}": A / f"stage408/local/gram_start{s}.npz" if form == "p8" else O / f"local/gram_code_u{s}.npz" for s in SEEDS}}
    where |= {"rc0": "c0", "rc1": "c1", "rc2": "c2", "ra": "a"} if form == "p8" else {"rc0": "Rc0", "rc1": "Rc1", "rc2": "Rc2", "ra": "Ra"}
    x = {}
    for n, f in where.items():
        f = (A / (f"stage400/local/gram_p8{f}.npz" if form == "p8" else f"stage384/local/gram_{f}.npz")) if isinstance(f, str) else f
        with np.load(f) as d:
            for v in (0, 1):
                x[n, v] = Set(d[f"all_{v}"][0], tr, te, solve=not ten)
    whole = {f"{k}{s}" for k in "cau" for s in SEEDS}
    total, share = sum(x[n, v].k for n in whole for v in (0, 1)), {}

    at = np.ix_(te, te)

    def cell(a, b):
        p, q = x[a], x[b]
        if ten:
            rest = total - sum(x[n, v].k for n in {a[0], b[0]} & whole for v in (0, 1))
            top = patterns(rest, tr)
            new = [without(z.k, top, tr) for z in (p, q)]
            for n, z, y in ((a[0], p, new[0]), (b[0], q, new[1])):
                share.setdefault(n[0], []).append(1 - np.trace(y[at]) / np.trace(z.k[at]))
            p, q = (Set(y, tr, te) for y in new)
        e, g = predicted(p, q), predicted(q, p)
        return (*cka_between(p.k[at], q.k[at], groups), e[:2], g[:2])

    out = {}
    for label, pairs in ROWS.items():
        for v, view in enumerate(VIEWS):
            out[f"{label}; {view}"] = summary([cell((a, v), (b, v)) for a, b in pairs], groups)
    for label, runs in INSIDE.items():
        out[label] = summary([cell((n, 0), (n, 1)) for n in runs], groups)
    for label, runs in ITSELF.items():
        for v, view in enumerate(VIEWS):
            out[f"{label}; {view}"] = summary([cell((n, v), (n, v)) for n in runs], groups)
    mixed = np.random.default_rng(12).permutation(272)
    if not ten:
        out["control: contrastive with the autoencoder of other people, CKA"] = float(np.mean([cka(x[f"c{s}", v].k[at], x[f"a{s}", v].k[at][np.ix_(mixed, mixed)]) for s in SEEDS for v in (0, 1)]))
    if ten:
        out["spread of the 272 that the ten patterns hold"] = {w: float(np.mean(share[k])) for k, w in (("c", "contrastive"), ("a", "autoencoder"), ("u", "untrained"), ("r", "regions"))}
    return f"{'8 mm averages' if form == 'p8' else 'codes'}, {'ten strongest patterns out' if ten else 'whole'}", out


def run(a):
    from joblib import Parallel, delayed

    import read406 as V

    O, A = a.o, a.adni
    (O / "local").mkdir(parents=True, exist_ok=True)
    link = O / "local/people.npz"
    if not link.exists():
        link.symlink_to((A / "stage384/local/people.npz").resolve())
    who = [np.load(A / f"{s}/ids.npy").astype(str) for s in ("stage384", "stage400", "stage406")]
    if not all(np.array_equal(who[0], w) for w in who):
        raise SystemExit("the saved products are of other people, or in another order")
    for s in SEEDS:  # the starts' codes were read but their products not kept
        k, wide, _ = V.products(A / "stage406", f"code_u{s}")
        np.savez(O / f"local/gram_code_u{s}.npz", **{f"all_{v}": k[v] for v in range(2)})
    out = dict(Parallel(n_jobs=a.jobs)(delayed(layer)(O, A, f, t) for f in ("p8", "code") for t in (False, True)))
    (O / "alike.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    for k, rows in out.items():
        print(f"\n{k.upper()}")
        for label, r in rows.items():
            print(f"  {label}: " + (f"CKA {f3(r['CKA'])} range {r['CKA range'][0]:.3f} to {r['CKA range'][1]:.3f}; first predicts second {f3(r['first predicts second'])} range {r['first predicts second range'][0]:.3f} to {r['first predicts second range'][1]:.3f}; second predicts first {f3(r['second predicts first'])}; {r['pairs']} pairs" if isinstance(r, dict) and "CKA" in r else str(r)))
    print("ALIKE COMPLETE", flush=True)


if __name__ == "__main__":
    import alike411  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("test", "run"))
    p.add_argument("o", type=Path, nargs="?")
    p.add_argument("--adni", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    alike411.test() if a.cmd == "test" else alike411.run(a)
