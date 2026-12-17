"""Stage 235's readout (rules in causal/stage235/NOTES.md): own parts read without targets that share the readout's
folds.

Stage 156's own part of a measure is the measure minus its cross-fitted kernel-ridge prediction from every other group
(`region_adni.unique_parts`, through `crop_gate.residual`, KFold(5, shuffle, seed 0)). The readout (`crop_gate.kernel_r2`,
`score212.fast_reads`) uses the same folds on the same rows. So in each readout fold the training rows' targets come
from base fits that saw the held rows, which biases a read by an amount that depends on how much the representation
encodes the other groups (stage 208; this stage's simulation).

The corrected read is stage 209's design: the other groups plus the representation against the other groups alone,
inside one cross-fit. In each outer fold (the readout's folds):
  - the held rows' target is the original own part: the measure minus the base fitted on the fitting rows (exactly
    stage 156's, since its folds are the readout's);
  - the representation's readout (fast_reads' grid, the same kernels and solves) is fitted on the fitting rows'
    honest residuals: each fitting row's measure minus a base fitted without it (an inner KFold over the fitting rows
    only). No held row enters anything that predicts it;
  - the read is the R2 of that prediction of the held rows' own parts, per column, columns weighted by the own parts'
    variances: stage 156's statistic, with only the readout's training targets changed.

Torch-free. Needs crop_gate (stage 156) and score212 (stage 212) on the path.
"""

import numpy as np

OUTER, INNER = 5, 3  # crop_gate.kernel_r2: KFold(5, shuffle, seed 0) around GridSearchCV(cv=3)
HONEST_K, HONEST_SEED = 5, 235  # the inner split of each outer fold's fitting rows for the honest residuals


def outer_splits(n, seed=0):
    """The readout's folds as (fitting rows, held rows), in KFold's order (score212.folds_of gives the held rows)."""
    from sklearn.model_selection import KFold

    return [(tr, te) for tr, te in KFold(OUTER, shuffle=True, random_state=seed).split(np.zeros((n, 1)))]


def grid_fit(xt, tt, xo):
    """score212.fast_reads' work for one outer fold, every column of tt at once: per column, (alpha, gamma) chosen by
    the mean R2 over KFold(3) of the fitting rows (GridSearchCV's choice; ties to the first in ParameterGrid's order),
    refit on all fitting rows, predicting xo. Returns (predictions for xo, best inner mean R2 per column)."""
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.model_selection import KFold

    import crop_gate as G
    import score212 as SC2

    alphas, gammas = list(G.GRID["alpha"]), list(G.GRID["gamma"])
    m = tt.shape[1]
    scores = np.zeros((INNER, len(alphas), len(gammas), m))
    for i, (itr, ite) in enumerate(KFold(INNER).split(xt)):
        y = tt[ite]
        total = ((y - y.mean(0)) ** 2).sum(0)
        for gi, g in enumerate(gammas):
            k = rbf_kernel(xt[itr], gamma=g)
            kte = rbf_kernel(xt[ite], xt[itr], gamma=g)
            for ai, a in enumerate(alphas):
                p = kte @ SC2.solve_pos(k, tt[itr], a)
                scores[i, ai, gi] = 1 - ((y - p) ** 2).sum(0) / total
    flat = scores.mean(0).reshape(len(alphas) * len(gammas), m)
    best = flat.argmax(0)
    inner = flat[best, np.arange(m)]
    pred = np.zeros((len(xo), m))
    for b in np.unique(best):
        cols = np.flatnonzero(best == b)
        a, g = alphas[b // len(gammas)], gammas[b % len(gammas)]
        dual = SC2.solve_pos(rbf_kernel(xt, gamma=g), tt[:, cols], a)
        pred[:, cols] = rbf_kernel(xo, xt, gamma=g) @ dual
    return pred, inner


def reads_folds(features, train_targets, splits):
    """fast_reads with each outer fold's own training targets: features standardized over all rows (as fast_reads);
    train_targets[f] holds split f's fitting rows' targets. With train_targets[f] = t[fitting rows] for the
    standardized targets t this is fast_reads exactly. Returns (out-of-fold predictions, inner best per fold)."""
    import crop_gate as G

    x = G.standardized(features)
    m = train_targets[0].shape[1]
    pred = np.zeros((len(x), m))
    inner = np.zeros((len(splits), m))
    for f, (tr, te) in enumerate(splits):
        pred[te], inner[f] = grid_fit(x[tr], train_targets[f], x[te])
    return pred, inner


def standardized_cols(y):
    import crop_gate as G

    return np.column_stack([G.standardized(y[:, j].reshape(-1, 1))[:, 0] for j in range(y.shape[1])])


def base_oof(base_x, y, splits):
    """Stage 156's own parts by the fast path: y (standardized per column) minus its out-of-fold kernel-ridge
    prediction from base_x (standardized), the base chosen per column as crop_gate.residual chooses it."""
    t = standardized_cols(y)
    pred, _ = reads_folds(base_x, [t[tr] for tr, _ in splits], splits)
    return t - pred


def honest_targets(base_x, y, splits, k=HONEST_K, seed=HONEST_SEED):
    """For each outer split (tr, te): the fitting rows' residuals of y (standardized per column, as crop_gate.residual
    takes it) from the same base, each fitting row predicted by a base fitted without it (KFold(k, shuffle, seed) over
    tr). The held rows te enter nothing. Returns one (len(tr), columns) array per split."""
    import crop_gate as G

    x = G.standardized(base_x)
    t = standardized_cols(y)
    return [honest_rows(x, t, tr, k, seed) for tr, _ in splits]


def honest_rows(x, t, rows, k=HONEST_K, seed=HONEST_SEED):
    """t's residuals on `rows` from the base, each row predicted by a base fitted on the other rows of `rows` only."""
    from sklearn.model_selection import KFold

    r = np.zeros((len(rows), t.shape[1]))
    for a, b in KFold(k, shuffle=True, random_state=seed).split(rows):
        p, _ = grid_fit(x[rows[a]], t[rows[a]], x[rows[b]])
        r[b] = t[rows[b]] - p
    return r


def nested_targets(base_x, y, splits, k=HONEST_K, seed=HONEST_SEED):
    """The honest targets one level further down: per outer split, the fitting rows' honest residuals (for the refit)
    and, for each of the readout's KFold(3) splits of the fitting rows (I1 fit, I2 scored), I1's honest residuals
    within I1 and I2's residuals from the base fitted on I1. Then no row's target in the readout's inner grid search
    comes from a base that saw the rows it is scored against."""
    from sklearn.model_selection import KFold

    import crop_gate as G

    x = G.standardized(base_x)
    t = standardized_cols(y)
    out = []
    for tr, _ in splits:
        inner = []
        for itr, ite in KFold(INNER).split(tr):
            a, b = tr[itr], tr[ite]
            inner.append((honest_rows(x, t, a, k, seed), t[b] - grid_fit(x[a], t[a], x[b])[0]))
        out.append({"refit": honest_rows(x, t, tr, k, seed), "inner": inner})
    return out


def grid_fit_nested(xt, nt, xo):
    """grid_fit with the nested targets of one outer split (`nt`): each inner split's fit on its own training targets
    (centred on its rows, the centre added back), scored against its own test targets; the refit on nt["refit"]
    (centred likewise). Returns (predictions for xo, best inner mean R2 per column)."""
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.model_selection import KFold

    import crop_gate as G
    import score212 as SC2

    alphas, gammas = list(G.GRID["alpha"]), list(G.GRID["gamma"])
    m = nt["refit"].shape[1]
    scores = np.zeros((INNER, len(alphas), len(gammas), m))
    for i, ((itr, ite), (ya, yb)) in enumerate(zip(KFold(INNER).split(xt), nt["inner"])):
        ca = ya.mean(0)
        total = ((yb - yb.mean(0)) ** 2).sum(0)
        for gi, g in enumerate(gammas):
            k = rbf_kernel(xt[itr], gamma=g)
            kte = rbf_kernel(xt[ite], xt[itr], gamma=g)
            for ai, a in enumerate(alphas):
                p = kte @ SC2.solve_pos(k, ya - ca, a) + ca
                scores[i, ai, gi] = 1 - ((yb - p) ** 2).sum(0) / total
    flat = scores.mean(0).reshape(len(alphas) * len(gammas), m)
    best = flat.argmax(0)
    inner = flat[best, np.arange(m)]
    c = nt["refit"].mean(0)
    pred = np.zeros((len(xo), m))
    for b in np.unique(best):
        cols = np.flatnonzero(best == b)
        a, g = alphas[b // len(gammas)], gammas[b % len(gammas)]
        dual = SC2.solve_pos(rbf_kernel(xt, gamma=g), nt["refit"][:, cols] - c[cols], a)
        pred[:, cols] = rbf_kernel(xo, xt, gamma=g) @ dual + c[cols]
    return pred, inner


def nested_reads(features, nested, u, splits):
    """The corrected read with nested targets: (predictions in the units of standardized u, inner best per fold)."""
    import crop_gate as G

    x = G.standardized(features)
    m = nested[0]["refit"].shape[1]
    pred = np.zeros((len(x), m))
    inner = np.zeros((len(splits), m))
    for f, (tr, te) in enumerate(splits):
        pred[te], inner[f] = grid_fit_nested(x[tr], nested[f], x[te])
    mu, sd = u.mean(0), u.std(0)
    return (pred - mu) / np.where(sd > 0, sd, 1.0), inner


def corrected_reads(features, honest, u, splits):
    """The representation's readout fitted on each outer fold's honest residuals (centred on the fitting rows, the
    centre added back), predicting the held rows. Returns (predictions in the units of standardized u, inner best per
    fold), so score212.read_of(standardized u, predictions, ...) is the corrected read."""
    centres = [r.mean(0) for r in honest]
    pred, inner = reads_folds(features, [r - c for r, c in zip(honest, centres)], splits)
    for (_, te), c in zip(splits, centres):
        pred[te] += c
    mu, sd = u.mean(0), u.std(0)
    return (pred - mu) / np.where(sd > 0, sd, 1.0), inner


def original_reads(features, u, splits):
    """Stage 156's read (score212.fast_reads) on the same splits: (predictions in standardized-u units, inner)."""
    t = standardized_cols(u)
    return reads_folds(features, [t[tr] for tr, _ in splits], splits)


def honest_weights(honest, ms):
    """Per outer fold, the fitting rows' honest-residual variances of columns ms (the training-fold choice's weights)."""
    return [r[:, ms].var(0) for r in honest]


def chosen(names, preds, inners, splits, ms, weights):
    """score212.chosen with per-fold weights: in each outer fold the representation with the best training-fold score
    (inner best mean R2, columns weighted by `weights[f]`) predicts the held rows. Returns (predictions, picks)."""
    import region_adni as R

    n = len(preds[names[0]])
    p = np.zeros((n, preds[names[0]].shape[1]))
    picks = []
    for f, (_, te) in enumerate(splits):
        w = weights[f]
        scores = [R.weighted(inners[c][f, ms], w) if len(ms) > 1 else inners[c][f, ms[0]] for c in names]
        c = names[int(np.argmax(scores))]
        picks.append(c)
        p[np.ix_(te, ms)] = preds[c][np.ix_(te, ms)]
    return p, picks


def group_read(t, p, ms, w, idx=None):
    """score212.read_of: per-column R2 of p[:, ms] against t, weighted by w (the own parts' variances)."""
    import score212 as SC2

    return SC2.read_of(t, p, ms, w, idx)


def paired_interval(t, pa, pb, ms, w, seed, resamples=1000):
    """95% interval of read(a) - read(b) over subject resamples (paired), as stages 212-227."""
    rng = np.random.default_rng(seed)
    n = len(t)
    draws = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        draws.append(group_read(t, pa, ms, w, idx) - group_read(t, pb, ms, w, idx))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def call(gain, interval, margin):
    """"above" (at least margin more, interval above zero), "below" (at least margin less, interval below zero) or
    "level"."""
    lo, hi = interval
    return "above" if gain >= margin and lo > 0 else "below" if gain <= -margin and hi < 0 else "level"
