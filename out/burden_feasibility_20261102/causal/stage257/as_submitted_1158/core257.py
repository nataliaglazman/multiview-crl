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
