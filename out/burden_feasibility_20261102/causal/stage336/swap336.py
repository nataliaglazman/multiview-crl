"""Stage 336 (rules in causal/stage336/NOTES.md, written 24 Dec 2026 before this code or any result): the scan swap, shared by the
practice run (sim336.py, PC) and the scorer (score336.py, cluster), so the two cannot drift. A reader is fitted on one scan type's
codes; the other scan type's codes reach it through a linear mapping. The reader is stage 281's (score260's wide grids), unchanged."""
import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
MARGIN = .02
FEW = (25, 50, 100, 200)
MAP_PENALTIES = tuple(np.logspace(-3, 5, 17))  # the reader's own penalties
FEW_SEED = 336


def scaled(fit, *others):
    mean, sd = fit.mean(0), fit.std(0) + 1e-12
    return [(a - mean) / sd for a in (fit, *others)]


def mapped(source_fit, target_fit, source_new):
    """The new people's codes from the source scan type, carried to the target scan type's by ridge regression (one penalty per
    target unit, by leave-one-out)."""
    x, new = scaled(source_fit, source_new)
    n, centre = len(x), target_fit.mean(0)
    y = target_fit - centre
    u, d, vt = np.linalg.svd(x, full_matrices=False)
    uy, best, coef = u.T @ y, np.full(y.shape[1], np.inf), np.zeros((x.shape[1], y.shape[1]))
    for penalty in MAP_PENALTIES:  # what sklearn's RidgeCV(alpha_per_target=True) does, in one decomposition
        keep = d**2 / (d**2 + penalty)
        left_out = (y - u @ (keep[:, None] * uy)) / (1 - 1 / n - u**2 @ keep)[:, None]
        error = (left_out**2).mean(0)
        better = error < best
        best[better] = error[better]
        coef[:, better] = vt.T @ ((d / (d**2 + penalty))[:, None] * uy[:, better])
    return new @ coef + centre


def unmapped(source_fit, target_fit, source_new):
    """No mapping: each scan type standardized on its own fitting people."""
    return scaled(source_fit, source_new)[1] * (target_fit.std(0) + 1e-12) + target_fit.mean(0)


def one_run(fit, new, y_fit, predict, extras=False):
    """fit, new: (2 scan types, people, units). Returns {way: (2, new people, measures)}: predictions by the reader of scan type v.
    same: scan type v's own codes. swap: the other scan type's codes, mapped."""
    out, few = {}, np.random.default_rng(FEW_SEED).permutation(fit.shape[1])
    for v in range(2):
        a, b = fit[v], fit[1 - v]
        rows = {"same": new[v], "swap": mapped(b, a, new[1 - v])}
        if extras:
            rows["nomap"] = unmapped(b, a, new[1 - v])
            for n in FEW:
                rows[f"few{n}"] = mapped(b[few[:n]], a[few[:n]], new[1 - v])
        stack = scaled(a, np.concatenate(list(rows.values())))
        pred = np.split(predict(stack[0], stack[1], y_fit)["kernel"], len(rows))
        for way, p in zip(rows, pred):
            out.setdefault(way, []).append(p)
    return {way: np.stack(p) for way, p in out.items()}


def boot_r2(y, p, idx):
    """adni_anchors.boot_r2 from each person's count in each resample: the same numbers, much faster."""
    n = len(y)
    count = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(np.float64)
    centred = y - y.mean(0)  # for precision only; the resample's own mean is taken out below
    return 1.0 - (count @ (y - p) ** 2) / (count @ centred**2 - (count @ centred) ** 2 / n)


def scores(pred, y, idx):
    """{way: (r2 (2, measures), resampled r2 (2, resamples, measures))}."""
    import adni_anchors as A

    return {way: (np.array([A.r2(y, q) for q in p]), np.array([boot_r2(y, q, idx) for q in p])) for way, p in pred.items()}


def means(r2, boot, keep):
    """Mean over the kept measures and both directions: (point, resamples)."""
    return float(r2[:, keep].mean()), boot[:, :, keep].mean((0, 2))


def interval(x):
    return [float(q) for q in np.percentile(x, [2.5, 97.5])]


def gaps(con, auto):
    """con, auto: seed -> {"same": (point, resamples), "swap": ...}. Both gaps, positive in favour of contrastive."""
    def number(runs, f):
        point = {s: f(r["same"][0], r["swap"][0]) for s, r in runs.items()}
        boot = np.median([f(r["same"][1], r["swap"][1]) for r in runs.values()], 0)
        return point, float(np.median(list(point.values()))), boot

    out = {}
    for name, f, sign in (("swapped", lambda same, swap: swap, 1), ("loss", lambda same, swap: same - swap, -1)):
        (pc, mc, bc), (pa, ma, ba) = number(con, f), number(auto, f)
        pairs = [sign * (c - a) for c in pc.values() for a in pa.values()]
        out[name] = {"point": sign * (mc - ma), "interval": interval(sign * (bc - ba)), "pairs": pairs, "contrastive": mc, "autoencoder": ma,
                     "contrastive_runs": pc, "autoencoder_runs": pa}
    return out


def counts(g):
    lo, hi = g["interval"]
    if g["point"] >= MARGIN and lo > 0 and min(g["pairs"]) > 0:
        return "contrastive"
    if g["point"] <= -MARGIN and hi < 0 and max(g["pairs"]) < 0:
        return "autoencoder"
    return "neither"


def verdict(g):
    loss, swapped = counts(g["loss"]), counts(g["swapped"])
    if loss == "contrastive" and swapped == "contrastive":
        return "Contrastive carries over between scan types better, and ends up better"
    if loss == "contrastive" and swapped == "neither":
        return "Contrastive loses less, but does not end up better"
    if loss == "neither" and swapped == "contrastive":
        return "Contrastive reads better, but the swap is not shown to be a strength"
    if loss == "autoencoder":
        return "The autoencoder carries over better"
    if all(abs(x) <= MARGIN for k in ("loss", "swapped") for x in g[k]["interval"]):
        return "No difference"
    return "Unresolved"
