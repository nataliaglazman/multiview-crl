"""Left-right pilot, described only (RULES.md): nothing here decides anything. Saved codes, group results only.

  python beside_pilot.py score OUT.json --adni DIR --home STAGE --anchors CSV --freesurfer CSV --manifest CSV [--jobs 8]
  python beside_pilot.py toy                made-up people: does "left and right check each other" work, and when does it fail?

1. BIAS     stage 371's test (stage 323's estimate) for the 16 memory measures, one scan: today's 16 regions, + usual, + left-right, and each arm alone.
2. SIDES    reading (left - right) of each of the 8 pairs; the left-right arm should lose here.
3. CHECK    two witnesses: stage 304's studies, the outcome read from the left codes (a) and from the right codes (b), five folds over all people.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = ("42", "1", "2")
PAIRS = {"hippocampus": ("ST29SV", "ST88SV"), "amygdala": ("ST12SV", "ST71SV"), "entorhinal volume": ("ST24CV", "ST83CV"), "entorhinal area": ("ST24SA", "ST83SA"), "entorhinal thickness": ("ST24TA", "ST83TA"),
         "parahippocampal volume": ("ST44CV", "ST103CV"), "parahippocampal area": ("ST44SA", "ST103SA"), "parahippocampal thickness": ("ST44TA", "ST103TA")}
MEASURES = [x for p in PAIRS.values() for x in p]
LEFT, RIGHT = (9, 3, 7, 4, 12, 15), (10, 5, 0, 6, 14, 11)  # today's regions by side; the four midline ones are in neither
LEAST = 0.15  # the two readings must agree at least this much in the people scored on
RIDGE = np.logspace(-1, 5, 13)


def two_witnesses(w, t, o, a, b, least=LEAST):
    """Per column (a study), the treatment's effect with nothing adjusted, with both readings adjusted for, and corrected for the readings' errors.
    w (resamples, people): weights. Corrected: a's and b's errors are taken to be unrelated to each other, to t and to o. Where a and b agree less than
    `least`, the plain one is used. Returns (nothing, plain, corrected, share corrected), each (resamples, columns)."""
    s = w.sum(1, keepdims=True)
    mean = {k: w @ v / s for k, v in (("t", t), ("o", o), ("a", a), ("b", b))}
    v = {"t": t, "o": o, "a": a, "b": b}
    c = lambda i, j: w @ (v[i] * v[j]) / s - mean[i] * mean[j]
    tt, to, ta, tb, oa, ob, aa, bb, ab = (c(*x) for x in ("tt", "to", "ta", "tb", "oa", "ob", "aa", "bb", "ab"))
    nothing = to / tt
    det = aa * bb - ab**2
    ga, gb = (ta * bb - tb * ab) / det, (tb * aa - ta * ab) / det
    plain = (to - ga * oa - gb * ob) / (tt - ga * ta - gb * tb)
    use = ab / np.sqrt(aa * bb) >= least
    safe = np.where(use, ab, 1)
    below = tt - ta * tb / safe
    use &= below > 0
    corrected = (to - (ta * ob + oa * tb) / (2 * safe)) / np.where(use, below, 1)
    return nothing, plain, np.where(use, corrected, plain), use


def reading(x, y, folds):
    """Out-of-fold ridge reading of every column of y from the code x; one penalty a column, by leave-one-out on the fitting people."""
    out = np.empty_like(y)
    for h in folds:
        f = np.setdiff1d(np.arange(len(x)), h)
        mu, sd = x[f].mean(0), x[f].std(0) + 1e-12
        u, d, vt = np.linalg.svd((x[f] - mu) / sd, full_matrices=False)
        ym = y[f].mean(0)
        uy, best, loss = u.T @ (y[f] - ym), None, None
        for lam in RIDGE:
            k = (d**2 / (d**2 + lam))[:, None]
            lev = 1 / len(f) + (u**2 * k.T).sum(1)
            e = (((y[f] - ym - u @ (k * uy)) / (1 - lev)[:, None]) ** 2).mean(0)
            coef = vt.T @ (uy * (d / (d**2 + lam))[:, None])
            if best is None:
                best, loss = coef, e
            else:
                best, loss = np.where(e < loss, coef, best), np.minimum(e, loss)
        out[h] = ym + ((x[h] - mu) / sd) @ best
    return out


def summary(est, q):
    """est (resamples, q * k) minus the truth 1. Per measure: |bias| and spread over its studies and their joint size, then the mean over measures."""
    e = est.reshape(len(est), q, -1) - 1
    bias, spread = e.mean(2), e.std(2, ddof=1)
    return {"bias": bias.mean(1), "size of bias": np.abs(bias).mean(1), "spread": spread.mean(1), "error": np.sqrt(bias**2 + spread**2).mean(1)}


def ends(v):
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return [round(float(x), 4) for x in (v[0], lo, hi)]


def score(a):
    import adni_anchors as A
    import bias304 as F
    import both304 as B
    import code_to_code as T
    import ways323 as M
    from joblib import Parallel, delayed

    adni, home = Path(a.adni), Path(a.adni) / a.home / "exports"
    spec = {f"today_{s}": adni / f"stage330/joined/F16_s{s}.npz" for s in SEEDS} | {f"{arm}_{s}": home / f"{arm}_s{s}_last.npz" for arm in ("usual", "leftright") for s in SEEDS}
    reps, ids = A.representations({k: str(v) for k, v in spec.items()}, {}, [], None)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held = rows >= len(ids[0])
    x = {(k, h): B.block(r, h)[rows] for k, r in reps.items() for h in ("T1", "FLAIR")}
    m = y[:, [list(names).index(n) for n in MEASURES]]
    print("PEOPLE", int((~held).sum()), int(held.sum()), flush=True)
    codes = {}
    for s in SEEDS:
        for h in ("T1", "FLAIR"):
            now = x[f"today_{s}", h]
            codes["today", s, h] = now
            for arm in ("usual", "leftright"):
                codes[f"today + {arm}", s, h], codes[f"{arm} alone", s, h] = np.hstack([now, x[f"{arm}_{s}", h]]), x[f"{arm}_{s}", h]
    kinds = list(dict.fromkeys(k for k, _, _ in codes))
    over = lambda got, k: np.mean([got[k, s, h] for s in SEEDS for h in ("T1", "FLAIR")], axis=0)
    out = {"people": [int((~held).sum()), int(held.sum())]}
    # 1. bias left, stage 371's way
    keys = list(codes)
    got = dict(zip(keys, Parallel(a.jobs)(delayed(M.estimate)(codes[k], m, MEASURES, held, seed) for k in keys)))
    ways = {"usual adjustment": M.WAYS.index("as now"), "gentler": M.WAYS.index(M.GENTLE)}
    out["bias left"] = {w: {k: ends(over({q: got[q][2][i].mean(1) for q in keys}, k)) for k in kinds} for w, i in ways.items()}
    out["bias left"]["nothing adjusted"] = ends(got[keys[0]][0].mean(1))
    for w, i in ways.items():
        d = {q: got[q][2][i].mean(1) for q in keys}
        out["bias left"][w + ", left-right minus usual (beside today's)"] = ends(over(d, "today + leftright") - over(d, "today + usual"))
    # 2. left minus right
    z = (m - m[~held].mean(0)) / m[~held].std(0)
    d = z[:, ::2] - z[:, 1::2]
    w = F.weights(int(held.sum()), seed)
    def side(k):
        fit, new = T.standardize(codes[k][~held], codes[k][held])
        return 1 - F.unread(w, d[held], F.reader(fit, new, d[~held])["kernel"])
    got = dict(zip(keys, Parallel(a.jobs)(delayed(side)(k) for k in keys)))
    out["left minus right, R2"] = {k: {"mean of 8": ends(over(got, k).mean(1)), **dict(zip(PAIRS, map(ends, over(got, k).T)))} for k in kinds}
    out["left minus right, R2"]["left-right minus usual (beside today's)"] = ends((over(got, "today + leftright") - over(got, "today + usual")).mean(1))
    # 3. left and right check each other
    zm = (m - m.mean(0)) / m.std(0)
    drawn = [F.studies(zm[:, j], n) for j, n in enumerate(MEASURES)]
    t, o = (np.hstack([v[i] for v in drawn]) for i in (0, 1))
    folds = T.fold_list(len(m))
    def check(k):
        arm, s, h = k
        c = x[f"{arm}_{s}", h]
        parts = [np.hstack([c[:, 32 * g : 32 * g + 32] for g in side]) for side in (LEFT, RIGHT)] if arm == "today" else [c[:, :32], c[:, 32:]]
        p = [reading(v, o, folds)[held] for v in parts]
        got = two_witnesses(w, t[held], o[held], *p)
        return {n: summary(v, len(MEASURES)) for n, v in zip(("nothing", "plain", "corrected"), got)}, float(got[3][0].mean())
    keys = [(arm, s, h) for arm in ("today", "usual", "leftright") for s in SEEDS for h in ("T1", "FLAIR")]
    got = dict(zip(keys, Parallel(a.jobs)(delayed(check)(k) for k in keys)))
    out["left and right check each other"] = {arm: {
        **{n: {q: ends(np.mean([got[arm, s, h][0][n][q] for s in SEEDS for h in ("T1", "FLAIR")], axis=0)) for q in ("bias", "size of bias", "spread", "error")} for n in ("nothing", "plain", "corrected")},
        "error, corrected minus plain": ends(np.mean([got[arm, s, h][0]["corrected"]["error"] - got[arm, s, h][0]["plain"]["error"] for s in SEEDS for h in ("T1", "FLAIR")], axis=0)),
        "share of studies corrected": round(float(np.mean([got[arm, s, h][1] for s in SEEDS for h in ("T1", "FLAIR")])), 3)} for arm in ("today", "usual", "leftright")}
    # matching, from the exports' own notes (aggregates)
    out["own partner found"] = {}
    for f in sorted(home.glob("*.npz")):
        with np.load(f) as v:
            note = json.loads(str(v["meta"]))
        out["own partner found"][f"{f.stem} (step {note['step']})"] = note["match"]
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("BESIDE", a.out, flush=True)


def toy(n=982, new=272, k=100, repeats=6):
    """Left measure m; the right one correlates .65 with it. Each side's code is 32 noisy mixtures of that side's anatomy. `both`: how much the two codes'
    mistakes share (a scan's own error seen on both sides). `anatomy`: something other than m that both sides show and that the outcome does not need."""
    print("made-up people; the true effect is 1; error = root of bias^2 + spread^2 over 100 studies, scored on 272")
    print(f"{'case':58s} {'nothing':>8s} | {'plain: bias':>11s} {'spread':>7s} {'error':>6s} | {'corrected: bias':>15s} {'spread':>7s} {'error':>6s} | used  R2 of m from left, right")
    for title, noise, both, r in (("own mistakes only, readable", 1.5, 0, .65), ("own mistakes only, hard to read", 4, 0, .65), ("sides alike at .8, hard to read", 4, 0, .8), ("a third of the mistakes shared, hard to read", 4, .33, .65),
                                  ("two thirds shared, hard to read", 4, .67, .65), ("one-sided measure (r 0)", 1.5, 0, 0)):
        rows = []
        for s in range(repeats):
            g = np.random.default_rng([28, s])
            left = g.standard_normal(n)
            right = r * left + np.sqrt(1 - r * r) * g.standard_normal(n)
            other, common = g.standard_normal((n, 4)), g.standard_normal(n)
            own = lambda: np.sqrt(both) * common + np.sqrt(1 - both) * g.standard_normal(n)
            code = lambda side: np.column_stack([side + noise / 2 * own(), other + .5 * g.standard_normal((n, 4))]) @ np.random.default_rng([5, s, int(side is left)]).standard_normal((5, 32)) + .3 * g.standard_normal((n, 32))
            p = 0.1 + 0.8 / (1 + np.exp(-left[:, None]))
            t = (g.random((n, k)) < p).astype(float)
            o = left[:, None] + t + g.standard_normal((n, k))
            order = g.permutation(n)
            folds = np.array_split(order, 5)
            held = np.arange(n - new, n)
            cl, cr = code(left), code(right)
            a, b = reading(cl, o, folds), reading(cr, o, folds)
            got = two_witnesses(np.ones((1, new)), t[held], o[held], a[held], b[held])
            q = [summary(v, 1) for v in got[:3]]
            r2 = [np.corrcoef(reading(c, left[:, None], folds)[:, 0], left)[0, 1] ** 2 for c in (cl, cr)]
            rows.append([q[0]["bias"][0]] + [q[i][z][0] for i in (1, 2) for z in ("bias", "spread", "error")] + [got[3].mean(), *r2])
        v = np.mean(rows, 0)
        print(f"{title:58s} {v[0]:8.2f} | {v[1]:11.2f} {v[2]:7.2f} {v[3]:6.2f} | {v[4]:15.2f} {v[5]:7.2f} {v[6]:6.2f} | {v[7]:4.0%}  {v[8]:.2f}, {v[9]:.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("score", "toy"))
    p.add_argument("out", nargs="?")
    for q in ("--adni", "--home", "--anchors", "--freesurfer", "--manifest"):
        p.add_argument(q)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    toy() if a.what == "toy" else score(a)
