"""Stage 281 (rules in causal/stage281/NOTES.md, written 20 Dec before this code or any result): the reader and rule F,
shared by noise check N (sim281.py, PC) and the scorer (score281.py, cluster), so the two cannot drift.

The reader is stage 187's cross-fitted K' (recross.cross_predict) with stage 260 W's grids (score260.make_predict_k),
plus stage 173's acquisition adjustment inside each fold when a covariate block is given. Per feature: the seeds' median
of the view-averaged held-out kernel R2 (width.per_measure), each seed's view average, and the difference R_stop - ae512
on paired resamples of the held-out people. Rule F's cells are fixed in NOTES.md.

Run with PYTHONPATH=<stage281>:<stage260>:<stage251>:<stage187>[:<stage90>]:<stage root>:shim:.
"""

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
BAR, MARGIN = 0.10, 0.05  # rule F: stage 187's readability bar; the margin on the difference
MIN_PEOPLE, MIN_HELD = 100, 50  # a label is read with 100 people; it enters the rules with 50 held out
BOOT_SEED_FS, BOOT_SEED = 181, 281  # resamples: stage 181's for FreeSurfer (as stage 187), 281 for each clinical group
CONTRASTIVE, AUTOENCODER = "contrastive only", "autoencoder only"
BOTH, NEITHER, UNRESOLVED = "both read", "neither", "unresolved"
CELLS = (CONTRASTIVE, AUTOENCODER, BOTH, NEITHER, UNRESOLVED)
NOT_FINITE = "not finite"  # a read that is not a number (a label constant on the held-out people): outside the cells


ENDS = ("gamma_low", "gamma_high", "alpha_low", "alpha_high", "first_low", "first_high")
COLUMNS = {"on": None}  # while a code is read: per label (column), how many of its fits sit at each end of each grid


def _track_columns():
    """Wrap score260.note (which only counts settings) so each fit's settings are also counted per label: for the
    described mark on a listed feature whose fits sit at a grid's end. Predictions are untouched."""
    import score260

    if getattr(score260.note, "stage281", False):
        return
    original = score260.note

    def note(grid, best, first_alpha, linear_alpha):
        original(grid, best, first_alpha, linear_alpha)
        rec = COLUMNS["on"]
        if rec is None:
            return
        ng, na, nr = len(grid["gammas"]), len(grid["alphas"]), len(grid["ridge"])
        g, a = np.asarray(best) // na, np.asarray(best) % na
        r = score260.grid_index(first_alpha, grid["ridge"])
        for key, hit in zip(ENDS, (g == 0, g == ng - 1, a == 0, a == na - 1, r == 0, r == nr - 1)):
            rec[key] = rec.get(key, 0) + hit.astype(np.int64)
        rec["fits"] = rec.get("fits", 0) + 1

    note.stage281 = True
    score260.note = note


def predict_k(grid):
    """Stage 260's predict_k for the named grid ("old": stage 187's, giving recross.predict_k exactly; "wide": W's),
    every fit's settings counted in score260.RECORD under score260.CURRENT["label"] (and per label in COLUMNS)."""
    import score260

    _track_columns()
    return score260.make_predict_k(score260.GRIDS[grid])


def cross_predict(x, y, folds, predict, cov=None):
    """recross.cross_predict(x, y, folds, standardize_y=False) with the reader given and, if cov is given, stage 173's
    adjustment: inside each fold y is residualized on [1, cov] by least squares fitted on the fitting rows, the held rows
    by the same coefficients, then read. Returns (y as scored, {readout: out-of-fold predictions})."""
    import code_to_code as T

    n = len(y)
    ys, pred = np.zeros(y.shape), {ro: np.zeros(y.shape) for ro in T.READOUTS}
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        x_fit, x_held = T.standardize(x[fit], x[held])
        y_fit, y_held = y[fit], y[held]
        if cov is not None:
            d_fit = np.column_stack([np.ones(len(fit)), cov[fit]])
            d_held = np.column_stack([np.ones(len(held)), cov[held]])
            coef = np.linalg.lstsq(d_fit, y_fit, rcond=None)[0]
            y_fit, y_held = y_fit - d_fit @ coef, y_held - d_held @ coef
        p = predict(x_fit, x_held, y_fit)
        for ro in T.READOUTS:
            pred[ro][held] = p[ro]
        ys[held] = y_held
    return ys, pred


def bank_rows(rep, v):
    """One view of a representation over the bank's people in order: training, then held out (validation, test)."""
    return np.concatenate([np.asarray(rep[3][v], dtype=np.float64), np.asarray(rep[4][v], dtype=np.float64)])


def read_group(reps, rows, n_train, y, predict, cov=None, labels=None, boot_seed=BOOT_SEED, folds=None):
    """Every representation (or `labels`) and view on one group of people: `rows` index the bank's order (training
    people first, sorted), y (len(rows), m). R2 over the group's people and over its held-out people (rows >= n_train),
    per readout, and the held-out kernel R2 on resamples of the held-out people (drawn once, shared by every code)."""
    import adni_anchors as A
    import code_to_code as T
    import score260

    rows = np.asarray(rows, dtype=int)
    if np.any(np.diff(rows) <= 0):
        raise ValueError("rows must be sorted and distinct")
    held = rows >= n_train
    if folds is None:
        folds = T.fold_list(len(rows))
    idx = A.boot_indices(int(held.sum()), seed=boot_seed)
    out = {"n": int(len(rows)), "held": int(held.sum()), "r2": {}, "r2h": {}, "boot": {}, "ends": {}}
    for label in labels or list(reps):
        score260.CURRENT["label"] = label
        COLUMNS["on"] = {}
        try:
            for v, view in enumerate(VIEWS):
                ys, pred = cross_predict(bank_rows(reps[label], v)[rows], y, folds, predict, cov)
                out["r2"].setdefault(label, {})[view] = {ro: A.r2(ys, pred[ro]) for ro in T.READOUTS}
                out["r2h"].setdefault(label, {})[view] = {ro: A.r2(ys[held], pred[ro][held]) for ro in T.READOUTS}
                out["boot"][(label, view)] = A.boot_r2(ys[held], pred["kernel"][held], idx)
            rec = COLUMNS["on"]
            if rec.get("fits"):
                out["ends"][label] = {k: rec[k] / rec["fits"] for k in ENDS}
        finally:
            COLUMNS["on"] = None
    return out


def ends_of(res, labs, j):
    """Feature j's share of fits at each end of each grid, over one code's seeds, views and folds (None if not
    counted)."""
    have = [lab for lab in labs if lab in res.get("ends", {})]
    if not have:
        return None
    return {k: float(np.mean([res["ends"][lab][k][j] for lab in have])) for k in ENDS}


def at_end(ends, share=0.5):
    """The grid ends where more than half a code's fits for the feature sit (the described mark)."""
    return [] if ends is None else [k for k in ENDS if ends[k] > share]


def code_stats(res, labs, key="r2h", readout="kernel"):
    """One code's seeds (labs): the seeds' median of the view-averaged R2 (m,), each seed's view average (seeds, m) and
    each view's seeds' median (views, m)."""
    each = np.array([[res[key][lab][v][readout] for v in VIEWS] for lab in labs])  # (seeds, views, m)
    return np.median(each.mean(1), axis=0), each.mean(1), np.median(each, axis=0)


def code_boot(res, labs):
    """The seeds' median of the view-averaged held-out kernel R2 on each resample: (resamples, m)."""
    return np.median([np.mean([res["boot"][(lab, v)] for v in VIEWS], axis=0) for lab in labs], axis=0)


def cell(r_r, r_a, lo, hi, seeds_r, seeds_a, bar=BAR, margin=MARGIN):
    """Rule F for one feature: r_r, r_a the two codes' reads; (lo, hi) the 95% interval of r_r - r_a; seeds_r, seeds_a
    each seed's view-averaged read."""
    if not np.all(np.isfinite([r_r, r_a, lo, hi, *seeds_r, *seeds_a])):
        return NOT_FINITE
    d = r_r - r_a
    if r_a < bar <= r_r and d >= margin and lo > 0 and min(seeds_r) > max(seeds_a):
        return CONTRASTIVE
    if r_r < bar <= r_a and -d >= margin and hi < 0 and min(seeds_a) > max(seeds_r):
        return AUTOENCODER
    if r_r >= bar and r_a >= bar:
        return BOTH
    if r_r < bar and r_a < bar:
        return NEITHER
    return UNRESOLVED


def features(res, names, labs_r, labs_a, bar=BAR, margin=MARGIN):
    """Rule F over one group's features: per feature, both codes' reads (point, per seed, per view), the difference
    with its interval, the seed condition and the cell."""
    pr, sr, vr = code_stats(res, labs_r)
    pa, sa, va = code_stats(res, labs_a)
    ds = code_boot(res, labs_r) - code_boot(res, labs_a)
    lo, hi = np.percentile(ds, [2.5, 97.5], axis=0)
    out = []
    for j, name in enumerate(names):
        out.append({
            "name": name, "R": float(pr[j]), "A": float(pa[j]), "delta": float(pr[j] - pa[j]), "lo": float(lo[j]),
            "hi": float(hi[j]), "R_seeds": [float(x) for x in sr[:, j]], "A_seeds": [float(x) for x in sa[:, j]],
            "R_views": [float(x) for x in vr[:, j]], "A_views": [float(x) for x in va[:, j]],
            "cell": cell(pr[j], pa[j], lo[j], hi[j], sr[:, j], sa[:, j], bar, margin)})
    return out


def counts(rows, in_rules=None):
    """Cells counted over the features (those `in_rules` says, if given); features whose read is not a number apart."""
    keep = [r for r in rows if in_rules is None or in_rules(r)]
    out = {c: sum(r["cell"] == c for r in keep) for c in CELLS}
    nf = sum(r["cell"] == NOT_FINITE for r in keep)
    if nf:
        out[NOT_FINITE] = nf
    return out
