"""Stage 327's comparisons (rules: causal/stage327/NOTES.md), used alike on the made-up data and on the scans.

  matched   F minus S at the stops, measure by measure: among measures of the same kind that are read equally well, do those
            that change more lose more?
  at_same   S's reading of one thing at the point of its own learning curve where it reads another as well as F does

Draws (resamples of the people, the point first) are always the last axis but for `matched`, where measures are.
"""

import numpy as np

NEAREST = 7  # S's checkpoints the line of at_same goes through
AROUND = 2  # a run is read at its stop and this many checkpoints either side


def near(x, stop):
    """The mean over the checkpoints (first axis) around the stop."""
    return x[max(0, stop - AROUND) : stop + AROUND + 1].mean(0)


def matched(f, s, lost, kinds, span):
    """f, s: draws x measures, R2 of the two codes; lost: the share of each measure's spread between people that two far visits do
    not share. Least squares over measures, gap = kind + b level + c level^2 + d lost, level the mean of the two readings.
    Returns d x span per draw: the extra loss of the measures that change (span: how much more they lose of their spread)."""
    kinds = np.asarray(kinds)
    own = np.stack([kinds == k for k in sorted(set(kinds))], 1).astype(float)
    out = []
    for a, b in zip(f, s):
        level = (a + b) / 2
        x = np.column_stack([own, level - level.mean(), (level - level.mean()) ** 2, lost])
        out.append(np.linalg.lstsq(x, a - b, rcond=None)[0][-1])
    return np.array(out) * span


def at_same(level_s, value_s, level_f, nearest=NEAREST):
    """S's value where S's level is level_f: a line through the `nearest` checkpoints of S by level.
    level_s, value_s: checkpoints x draws; level_f: draws."""
    order = np.argsort(np.abs(level_s - level_f), axis=0)[: min(nearest, len(level_s))]
    x, y = np.take_along_axis(level_s, order, 0), np.take_along_axis(value_s, order, 0)
    mx, my = x.mean(0), y.mean(0)
    slope = ((x - mx) * (y - my)).sum(0) / np.maximum(((x - mx) ** 2).sum(0), 1e-12)
    return my + slope * (level_f - mx)


def same_level(level_s, value_s, stop_s, level_f, value_f, stop_f):
    """F near its stop minus S where S's level is F's, S on its way up to its stop (and AROUND beyond): draws."""
    way = slice(0, stop_s + AROUND + 1)
    there = [at_same(level_s[way], value_s[way], x) for x in level_f[max(0, stop_f - AROUND) : stop_f + AROUND + 1]]
    return near(value_f, stop_f) - np.mean(there, 0)


def compare(gap, seeds, stops):
    """gap(arm, seed, arm, seed): draws, the second run minus the first. F minus S averaged over seeds, with an interval of 2
    standard errors that holds two noises: the people's (the resamples) and the runs' (rms gap of two runs of one arm, over
    both arms and all ordered pairs, divided by the root of the number of seeds)."""
    d = np.stack([gap(0, i, 1, i) for i in range(seeds)])
    m = d.mean(0)
    pairs = [gap(arm, i, arm, j)[0] for arm in range(2) for i in range(seeds) for j in range(seeds) if i != j]
    people, runs = float(m[1:].std()), float(np.sqrt(np.mean(np.square(pairs))))
    half = 2 * float(np.sqrt(people**2 + runs**2 / seeds))
    return {"point": float(m[0]), "lo": float(m[0]) - half, "hi": float(m[0]) + half, "seeds": [float(x) for x in d[:, 0]],
            "people": people, "runs": runs}
