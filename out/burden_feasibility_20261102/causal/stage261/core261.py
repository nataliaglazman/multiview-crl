"""Stage 261's measures (rules in causal/stage261/NOTES.md, written 18 Dec 12:18 before this code).

Everything is fitted on rows `tr` (the codes' training people) and read on rows `te` (people they never saw).
    read_w        stage 257's reader W (core257.read: core254.read_chain with gammas to .3), a block alone or beside a second
    predict       W on one split, predictions for the read rows in the target's own units
    cca           canonical correlation analysis of two blocks, fitted on the fitting rows
    share         P-type: the share of a target block's variance predicted (R2 weighted by each column's variance)
    unit_mean     Q-type: R2 averaged over the target's columns
Both R2s are computed for the point (counts row 0, ones) and for every resample of the read people at once (the other
rows of `counts`, multinomial weights), so every comparison is paired.
"""

import numpy as np

import core254 as C

GAMMAS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)  # stage 257's reader W
WEIGHTS = tuple((b / 4, 0.0, (4 - b) / 4) for b in range(4, -1, -1))  # (first block, unused, second block)
WIDTH, K64 = 32, 64
SEED, RESAMPLES = 261, 1000
MARGIN_FLOOR, MARGIN_CEILING = 0.02, 0.05
GRID_END, SEEN, MIN_FITS = 0.10, 0.02, 20  # stage 257's grid-end rule, amendment A1 included
ONE_SIDED = 0.025  # stage 261's amendment A1 (19 Dec): one margin, on the side curvature cannot reach
MARGINS_SHA = "873f90862f66"  # the full noise check's margins.json, which A1 rests on
A1_WORDS = {"R1": "the training adds", "R2": "complete", "R3": "cleaner than CCA"}
CCA_TOL = 1e-6


def read_w(first, second, targets, splits):
    """W on `first` alone and, if `second` is given, on `first` beside it as two weighted blocks: (alone, beside or
    None), each core254's {"pred", "inner", "picks"}. Equal to core257.read(first, {"s": second}, ...)."""
    extras = {} if second is None else {"P": [second]}
    r = C.read_chain(first, None, extras, targets, splits, gammas=GAMMAS, triples=WEIGHTS)
    return r["B"], r.get("P")


def predict(first, second, target, tr, te):
    """W fitted on rows tr, predicting rows te. target: (n, m). Returns ([alone, beside or None] predictions of the read
    rows in the target's units, [their picks per column])."""
    mu = target[tr].mean(0)
    alone, beside = read_w(first, second, [target[tr] - mu], [(tr, te)])
    preds = [alone["pred"][te] + mu, None if beside is None else beside["pred"][te] + mu]
    return preds, [alone["picks"][0], None if beside is None else beside["picks"][0]]


def inv_sqrt(s):
    vals, vecs = np.linalg.eigh(s)
    return (vecs / np.sqrt(vals)) @ vecs.T


def cca(t, f, tr, width=WIDTH):
    """CCA of blocks t and f (rows = people) fitted on rows tr. Returns (t's variates, f's variates, canonical
    correlations), the variates for every row, each with unit variance on the fitting rows."""
    mt, mf = t[tr].mean(0), f[tr].mean(0)
    a, b = t[tr] - mt, f[tr] - mf
    n = len(tr)
    wt, wf = inv_sqrt(a.T @ a / n), inv_sqrt(b.T @ b / n)
    u, s, vt = np.linalg.svd(wt @ (a.T @ b / n) @ wf)
    return (t - mt) @ (wt @ u[:, :width]), (f - mf) @ (wf @ vt.T[:, :width]), s[:width]


def cca_check(vt, vf, rho, tr):
    """G2: on the fitting rows each side's variates have identity covariance and their cross-covariance is diagonal with
    the canonical correlations. Returns the largest deviation."""
    a, b = vt[tr] - vt[tr].mean(0), vf[tr] - vf[tr].mean(0)
    n, eye = len(tr), np.eye(vt.shape[1])
    return float(max(np.abs(a.T @ a / n - eye).max(), np.abs(b.T @ b / n - eye).max(),
                     np.abs(a.T @ b / n - np.diag(rho)).max()))


def standardized(x, tr):
    """Each column to zero mean and unit variance on the fitting rows; columns constant there are dropped. Returns (the
    block, how many were dropped)."""
    sd = x[tr].std(0)
    keep = sd > 1e-12
    return (x[:, keep] - x[tr][:, keep].mean(0)) / sd[keep], int((~keep).sum())


def counts_matrix(n, resamples=RESAMPLES, seed=SEED):
    """Row 0: every read person once (the point). Rows 1..: resamples of the read people with replacement, as counts."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=resamples)]).astype(np.float64)


def _sums(y, yhat, counts):
    """Per resample and column: the squared error and the squares around that resample's mean."""
    sse = counts @ ((y - yhat) ** 2)
    s1, s2 = counts @ y, counts @ (y * y)
    return sse, s2 - s1 ** 2 / counts.sum(1, keepdims=True)


def share(y, yhat, counts):
    """P-type: 1 - summed squared error / summed squares, over all columns (each weighted by its variance)."""
    sse, sst = _sums(y, yhat, counts)
    return 1 - sse.sum(1) / sst.sum(1)


def unit_mean(y, yhat, counts):
    """Q-type: R2 per column, averaged over the columns."""
    sse, sst = _sums(y, yhat, counts)
    return (1 - sse / sst).mean(1)


def column_r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def at_end(picks):
    """Per column: whether W took its largest gamma or its largest alpha."""
    return np.array([p[1] == GAMMAS[-1] or p[2] == C.ALPHAS[-1] for p in picks])


def interval(values):
    """(point, low, high): values[0] is the point, values[1:] the resamples."""
    lo, hi = np.percentile(values[1:], [2.5, 97.5])
    return float(values[0]), float(lo), float(hi)


def words(rule, per_seed, m):
    """A rule's words from {seed: (point, low, high)}, two of three seeds."""
    n = lambda test: sum(test(*v) for v in per_seed.values()) >= 2  # noqa: E731
    if rule == "R2":
        if n(lambda p, lo, hi: p >= m and lo > 0):
            return "incomplete"
        return "complete" if n(lambda p, lo, hi: hi < m) else "unresolved"
    up, down = n(lambda p, lo, hi: p >= m and lo > 0), n(lambda p, lo, hi: p <= -m and hi < 0)
    said = {"R1": ("the training adds", "CCA does better"), "R3": ("cleaner than CCA", "less clean than CCA")}[rule]
    return said[0] if up else said[1] if down else "no different"


def words_a1(rule, per_seed, m=ONE_SIDED):
    """Amendment A1: only the outcome curvature cannot produce, in two of three seeds; otherwise "not decidable"."""
    n = sum(bool(hi < m) if rule == "R2" else bool(p >= m and lo > 0) for p, lo, hi in per_seed.values())
    return A1_WORDS[rule] if n >= 2 else "not decidable"


def grid_share(seen, ended):
    """The share of fits at the grid's end among the fits that read above .02; None (not judged) below 20 such fits."""
    return float(ended / seen) if seen >= MIN_FITS else None


def merge_tally(tallies):
    """measures' tallies summed over boxes."""
    out = {}
    for t in tallies:
        for k, row in t.items():
            o = out.setdefault(k, {"seen": 0, "large end": 0, "small end": 0, "settings": {}})
            for c in ("seen", "large end", "small end"):
                o[c] += row[c]
            for key, counts in row["settings"].items():
                d = o["settings"].setdefault(key, {})
                for value, n in counts.items():
                    d[value] = d.get(value, 0) + n
    return dict(sorted(out.items()))


def measures(t, f, reps, tr, te, counts):
    """One box's three measures. t, f: the box's 64 T1 and 64 FLAIR components (every row); reps: {"T1": {name: block},
    "FLAIR": {name: block}}, every row (the own components are added here as "own"). For each side and name:
        P   W predicts the other scan's components from the block: share of their variance predicted
        PG  the same from the block beside the own components (two blocks)
        Q   W predicts each of the block's standardized units from the other scan's components: R2 averaged over units
    each as values over `counts`' rows (row 0 the point). Also, per (measure, name): fits reading above .02 and those
    of them at the grid's large end (the rule), at its small end, and W's chosen settings (both described)."""
    other = {"T1": f, "FLAIR": t}
    out = {"P": {}, "PG": {}, "Q": {}, "dropped": 0}
    tally = {}

    def note(kind, rep, picks, y, yhat):
        seen = column_r2(y, yhat) > SEEN
        row = tally.setdefault(f"{kind}|{rep}", {"seen": 0, "large end": 0, "small end": 0, "settings": {}})
        row["seen"] += int(seen.sum())
        row["large end"] += int((seen & at_end(picks)).sum())
        row["small end"] += int((seen & np.array([p[1] == GAMMAS[0] or p[2] == C.ALPHAS[0] for p in picks])).sum())
        for p in picks:
            for key, value in (("scaling", p[0]), ("gamma", p[1]), ("alpha", p[2]), ("second block", p[3][2])):
                c = row["settings"].setdefault(key, {})
                c[str(value)] = c.get(str(value), 0) + 1

    for side in ("T1", "FLAIR"):
        y = other[side]
        own = {"T1": t, "FLAIR": f}[side]
        for name, x in [("own", own)] + list(reps[side].items()):
            (p, pg), (pk, pgk) = predict(x, None if name == "own" else own, y, tr, te)
            out["P"][f"{side}|{name}"] = share(y[te], p, counts)
            note("P", name, pk, y[te], p)
            if pg is not None:
                out["PG"][f"{side}|{name}"] = share(y[te], pg, counts)
                note("PG", name, pgk, y[te], pg)
        names = list(reps[side])
        units = [standardized(reps[side][n], tr) for n in names]
        out["dropped"] += sum(d for _, d in units)
        z = np.hstack([u for u, _ in units])
        (q, _), (qk, _) = predict(y, None, z, tr, te)
        at = 0
        for n, (u, _) in zip(names, units):
            cols = slice(at, at + u.shape[1])
            out["Q"][f"{side}|{n}"] = unit_mean(z[te][:, cols], q[:, cols], counts)
            note("Q", n, qk[cols], z[te][:, cols], q[:, cols])
            at += u.shape[1]
    out["tally"] = tally
    return out
