"""Stage 257's reader W and what a verdict's re-reading means (rules in causal/stage257/NOTES.md, written 17 Dec 22:25
before this code).

W is stage 254's reader N (core254.read_chain, unchanged) with gammas up to .3: one RBF kernel per block of features,
the blocks joined by weights in steps of 1/4, the components' own scale kept or evened out, alpha from .001 to 100, every
choice made per measure on training folds. `read` takes one block and up to two alternative second blocks at once.
"""

import numpy as np

import core254 as C

GAMMAS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
ALPHAS, SCALINGS = C.ALPHAS, C.SCALINGS
WEIGHTS = tuple((b / 4, 0.0, (4 - b) / 4) for b in range(4, -1, -1))  # (first block, unused, second block)
GRID_END, SEEN = 0.10, 0.02
MIN_FITS = 20  # amendment A1: four readable measures; with one, a single odd fit of five would pass the tenth
RANK = {"below": -1, "level": 0, "above": 1}


def read(first, seconds, targets, splits):
    """W on `first` alone and on `first` beside each of `seconds` ({name: block}, two at most). Returns {None: ..., name:
    ...}, each {"pred": (n, m), "inner": (folds, m), "picks": picks[fold][column] = (scaling, gamma, alpha, weights)}."""
    if len(seconds) > len(C.EXTRA_ARMS):
        raise ValueError(f"{len(seconds)} second blocks; at most {len(C.EXTRA_ARMS)}")
    arms = dict(zip(C.EXTRA_ARMS, seconds))
    r = C.read_chain(first, None, {a: [seconds[s]] for a, s in arms.items()}, targets, splits, gammas=GAMMAS,
                     triples=WEIGHTS)
    return {None: r["B"], **{s: r[a] for a, s in arms.items()}}


def held_to_old(features, targets, splits):
    """W held to the old reader's settings: core235's grid, every component to unit variance, one block, and (amendment
    A4) core235's order among settings that score the same: the smallest alpha, then the smallest gamma. read_chain
    takes the largest alpha among equal scores, so it runs once per alpha and the first best alpha is kept."""
    import crop_gate as G

    runs = [C.read_chain(features, None, {}, targets, splits, gammas=tuple(G.GRID["gamma"]), alphas=(a,),
                         scalings=("even",))["B"] for a in G.GRID["alpha"]]
    first = np.stack([r["inner"] for r in runs]).argmax(0)  # (folds, measures); argmax keeps the first of equal scores
    out = {"pred": np.zeros_like(runs[0]["pred"]), "inner": np.zeros_like(runs[0]["inner"]), "picks": []}
    for f, (_, te) in enumerate(splits):
        for c, i in enumerate(first[f]):
            out["pred"][te, c], out["inner"][f, c] = runs[i]["pred"][te, c], runs[i]["inner"][f, c]
        out["picks"].append([runs[i]["picks"][f][c] for c, i in enumerate(first[f])])
    return out


TIE, SAME_PRED = 1e-12, 1e-9  # amendment A5


def old_tables(features, targets, splits):
    """core235.reads_folds with every setting kept, by core235.grid_fit's own operations (amendment A5): scores[f]
    (settings, m) in its flat order (alpha outer, gamma inner) and preds[f] (settings, held rows of f, m)."""
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.model_selection import KFold

    import core235 as K
    import crop_gate as G
    import score212 as SC2

    alphas, gammas = list(G.GRID["alpha"]), list(G.GRID["gamma"])
    x = G.standardized(features)
    m = targets[0].shape[1]
    scores_out, preds_out = [], []
    for f, (tr, te) in enumerate(splits):
        xt, tt, xo = x[tr], targets[f], x[te]
        scores = np.zeros((K.INNER, len(alphas), len(gammas), m))
        for i, (itr, ite) in enumerate(KFold(K.INNER).split(xt)):
            y = tt[ite]
            total = ((y - y.mean(0)) ** 2).sum(0)
            for gi, g in enumerate(gammas):
                k = rbf_kernel(xt[itr], gamma=g)
                kte = rbf_kernel(xt[ite], xt[itr], gamma=g)
                for ai, a in enumerate(alphas):
                    p = kte @ SC2.solve_pos(k, tt[itr], a)
                    scores[i, ai, gi] = 1 - ((y - p) ** 2).sum(0) / total
        scores_out.append(scores.mean(0).reshape(len(alphas) * len(gammas), m))
        preds = np.zeros((len(alphas) * len(gammas), len(te), m))
        for b in range(len(alphas) * len(gammas)):
            a, g = alphas[b // len(gammas)], gammas[b % len(gammas)]
            preds[b] = rbf_kernel(xo, xt, gamma=g) @ SC2.solve_pos(rbf_kernel(xt, gamma=g), tt, a)
        preds_out.append(preds)
    return scores_out, preds_out


def chain_tables(features, targets, splits):
    """read_chain once per setting of the old grid, in the same flat order: scores (settings, folds, m), preds (settings,
    n, m). A setting's training score is computed by the same operations as in a call with the whole grid."""
    import crop_gate as G

    runs = [C.read_chain(features, None, {}, targets, splits, gammas=(g,), alphas=(a,), scalings=("even",))["B"]
            for a in G.GRID["alpha"] for g in G.GRID["gamma"]]
    return np.stack([r["inner"] for r in runs]), np.stack([r["pred"] for r in runs])


def rounding_ties(features, targets, splits, o_pred, held, cells, sd):
    """Amendment A5: whether each cell (fold, column) where W held to O's settings (`held`, held_to_old's output) is past
    1e-6 from O (`o_pred`, core235.reads_folds on the same targets) is a tie up to rounding: O's setting and the check's
    score within TIE of each other in both arithmetics, each path gives the other's predictions at both settings within
    SAME_PRED (in units of `sd`), and the two arithmetics' scores agree within TIE over the whole grid. One dict a cell."""
    import crop_gate as G

    alphas, gammas = list(G.GRID["alpha"]), list(G.GRID["gamma"])
    o_scores, o_preds = old_tables(features, targets, splits)
    r_scores, r_preds = chain_tables(features, targets, splits)
    out = []
    for f, c in cells:
        te = splits[f][1]
        so, sr = o_scores[f][:, c], r_scores[:, f, c]
        bo = int(np.argmax(so))
        _, g, a, _ = held["picks"][f][c]
        bt = alphas.index(a) * len(gammas) + gammas.index(g)
        gaps = [float(abs(so[bt] - so[bo])), float(abs(sr[bt] - sr[bo]))]
        spread = float(np.abs(so - sr).max())
        at_o = float(np.abs(r_preds[bo, te, c] - o_pred[te, c]).max() / sd[c])
        at_t = float(np.abs(o_preds[f][bt, :, c] - held["pred"][te, c]).max() / sd[c])
        out.append({"fold": int(f), "column": int(c),
                    "settings (alpha, gamma)": {"O": [alphas[bo // len(gammas)], gammas[bo % len(gammas)]], "check": [a, g]},
                    "score gap, O's arithmetic and read_chain's": gaps, "largest score difference over the grid": spread,
                    "read_chain at O's setting against O": at_o, "O's code at the check's setting against the check": at_t,
                    "tie up to rounding": bool(max(gaps) <= TIE and spread <= TIE and at_o <= SAME_PRED
                                               and at_t <= SAME_PRED)})
    return out


def at_grid_end(settings, reads, cols):
    """The share of fits that take the largest gamma or the largest alpha, over the measures `cols` that read above .02;
    None (not judged) when fewer than four do. settings[fold][column]; reads[column]."""
    seen = [row[j] for row in settings for j in cols if reads[j] > SEEN]
    return float(np.mean([s[1] == GAMMAS[-1] or s[2] == ALPHAS[-1] for s in seen])) if len(seen) >= MIN_FITS else None


def call(gain, low, high, m):
    return "above" if gain >= m and low > 0 else "below" if gain <= -m and high < 0 else "level"


def gains(t, w_pair, o_pair, cols, w, seed, resamples=1000):
    """One comparison x - y under both readers on the same subject resamples: {"W": (gain, low, high), "O": ..., "shift":
    W's gain minus O's}."""
    rng = np.random.default_rng(seed)

    def both(idx=None):
        gw, go = (C.group_read(t, x, cols, w, idx) - C.group_read(t, y, cols, w, idx) for x, y in (w_pair, o_pair))
        return gw, go, gw - go

    d = np.array([both(rng.integers(0, len(t), len(t))) for _ in range(resamples)])
    ends = np.percentile(d, [2.5, 97.5], axis=0)
    return {k: (float(v), float(ends[0, i]), float(ends[1, i])) for i, (k, v) in enumerate(zip(("W", "O", "shift"), both()))}


def moved(c, m):
    """How one comparison's call changes from O to W, and whether the shift itself is clear of zero that way."""
    was, now = call(*c["O"], m), call(*c["W"], m)
    up = RANK[now] - RANK[was]
    return {"O": was, "W": now, "flips": up != 0, "clear": bool(up > 0 and c["shift"][1] > 0 or up < 0 and c["shift"][2] < 0)}


def outcome(published, now, clear, ends):
    """The rules' words. ends: {representation: share at the grid's end, or None: not judged}."""
    if any(x is not None and x > GRID_END for x in ends.values()):
        return "grid-limited"
    if now == published:
        return "stands"
    return "changes clearly" if clear else "changes at the margin"
