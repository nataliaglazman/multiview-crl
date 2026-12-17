"""Stage 234's noise check (rules in causal/stage234/NOTES.md, written before any code or result): the margin m for
R234a and R234b, from nulls at the real n. Synthetic data only.

Each repeat: n = 1,014 subjects; two target groups of two columns each, own parts at R2 about .10 from the best box
(stage 230's generator: target weight .4, signal .8). Three candidate boxes: 0 and 1 carry the latents, each through
its own 64-wide mixing and noise; 2 is noise. Each candidate's 64 features are shared by the three arms; each arm adds
64 pure-noise features (W's per candidate; X's and P's one block per arm, shared by the candidates), so no arm holds
more than another. Each arm is read as stage 234 reads a family: score212.fast_reads per candidate, the candidate
chosen on training folds (score212.chosen), the read weighted by column variance (score212.read_of). Per group:
P - W, P - X and X - W, each with a paired bootstrap interval (1,000 resamples). Per repeat: the largest absolute
difference among the six whose interval excludes zero (0 if none). m = max(.02, the 95th percentile of that over the
repeats). Also reported: the false-positive rate at m and at .02, how often R234a would read "no gain" under the null,
the differences' spread and the interval width.

    python noise234.py OUT.json [--repeats 200] [--jobs 5] [--signal 0.8]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage212"), str(HERE.parent / "stage156")]

N, CANDIDATES, SIGNAL_BOXES, FEATURES, EXTRA, GROUPS, COLS = 1014, 3, 2, 64, 64, 2, 2
TARGET_WEIGHT = 0.4  # stage 230's: the own part's latent share; the best possible R2 is .16 / 1.16 = .138
RESAMPLES, FLOOR = 1000, 0.02
ARMS = ("W", "X", "P")
COMPARISONS = (("P", "W"), ("P", "X"), ("X", "W"))


def candidates(rng, latents, signal):
    """The candidates' shared 64 features: the first SIGNAL_BOXES carry the latents through their own mixing."""
    out = []
    for b in range(CANDIDATES):
        x = rng.standard_normal((N, FEATURES))
        if b < SIGNAL_BOXES:
            x += signal * latents @ rng.standard_normal((latents.shape[1], FEATURES))
        out.append(x)
    return out


def arm_sets(rng, shared):
    """Each arm's candidates: the shared features and 64 pure-noise features (W's per candidate, X's and P's shared)."""
    sets = {"W": [np.hstack([x, rng.standard_normal((N, EXTRA))]) for x in shared]}
    for arm in ("X", "P"):
        block = rng.standard_normal((N, EXTRA))
        sets[arm] = [np.hstack([x, block]) for x in shared]
    return sets


def family_reads(cands, targets, folds, cols):
    import score212 as SC2

    preds, inners = {}, {}
    t = None
    for b, x in enumerate(cands):
        t, preds[b], inners[b] = SC2.fast_reads(x, targets)
    names = list(range(len(cands)))
    out = {}
    for g, (ms, w) in cols.items():
        p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
        out[g] = (SC2.read_of(t, p, ms, w), p, picks)
    return t, out


def one(seed, signal):
    import score212 as SC2

    rng = np.random.default_rng([234, seed])
    latents = rng.standard_normal((N, GROUPS * COLS))
    targets = TARGET_WEIGHT * latents + rng.standard_normal((N, GROUPS * COLS))
    cols = {g: (list(range(g * COLS, (g + 1) * COLS)), targets[:, g * COLS:(g + 1) * COLS].var(0)) for g in range(GROUPS)}
    folds = SC2.folds_of(N)
    sets = arm_sets(rng, candidates(rng, latents, signal))
    reads = {}
    t = None
    for arm in ARMS:
        t, reads[arm] = family_reads(sets[arm], targets, folds, cols)
    boot = np.random.default_rng([234, 1, seed])
    idx = [boot.integers(0, N, N) for _ in range(RESAMPLES)]
    res = {"base_W": [reads["W"][g][0] for g in range(GROUPS)], "diffs": [], "lo": [], "hi": [], "which": [],
           "picked_signal": [], "picks_agree": []}
    for a, b in COMPARISONS:
        for g in range(GROUPS):
            ms, w = cols[g]
            pa, pb = reads[a][g][1], reads[b][g][1]
            draws = [SC2.read_of(t, pa, ms, w, i) - SC2.read_of(t, pb, ms, w, i) for i in idx]
            res["diffs"].append(float(reads[a][g][0] - reads[b][g][0]))
            res["lo"].append(float(np.percentile(draws, 2.5)))
            res["hi"].append(float(np.percentile(draws, 97.5)))
            res["which"].append(f"{a}-{b} g{g}")
    for arm in ARMS:
        for g in range(GROUPS):
            res["picked_signal"].append(float(np.mean([p < SIGNAL_BOXES for p in reads[arm][g][2]])))
    for g in range(GROUPS):
        res["picks_agree"].append(float(np.mean([len({reads[arm][g][2][f] for arm in ARMS}) == 1
                                                 for f in range(len(folds))])))
    called = [abs(d) for d, lo, hi in zip(res["diffs"], res["lo"], res["hi"]) if lo > 0 or hi < 0]
    res["largest_called"] = float(max(called)) if called else 0.0
    return res


def main(argv=None):
    from joblib import Parallel, delayed

    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--signal", type=float, default=0.8)
    a = p.parse_args(argv)
    t0 = time.time()
    runs = Parallel(n_jobs=a.jobs)(delayed(one)(s, a.signal) for s in range(a.repeats))
    largest = np.array([r["largest_called"] for r in runs])
    m = max(FLOOR, float(np.percentile(largest, 95)))
    diffs, lo, hi = (np.array([r[k] for r in runs]) for k in ("diffs", "lo", "hi"))
    which = runs[0]["which"]

    def fp(margin):
        return float(np.mean([((d >= margin) & (l > 0) | (d <= -margin) & (h < 0)).any()
                              for d, l, h in zip(diffs, lo, hi)]))

    pw = [i for i, w in enumerate(which) if w.startswith("P-W")]
    no_gain_both = float(np.mean((hi[:, pw] < m).all(1)))
    base = [b for r in runs for b in r["base_W"]]
    out = {"n": N, "repeats": a.repeats, "candidates": CANDIDATES, "signal_boxes": SIGNAL_BOXES,
           "features": FEATURES, "extra": EXTRA, "groups": GROUPS, "signal": a.signal,
           "base_read_W_median": float(np.median(base)),
           "base_read_W_p5_p95": [float(np.percentile(base, q)) for q in (5, 95)],
           "null_diff_sd": {w: float(diffs[:, i].std()) for i, w in enumerate(which)},
           "null_diff_p95_abs": float(np.percentile(np.abs(diffs), 95)),
           "interval_width_median": {w: float(np.median(hi[:, i] - lo[:, i])) for i, w in enumerate(which)},
           "largest_called_p95": float(np.percentile(largest, 95)), "margin": m,
           "false_positive_at_margin": fp(m), "false_positive_at_0.02": fp(FLOOR),
           "null_reads_no_gain_both_groups": no_gain_both,
           "signal_box_picked": float(np.mean([x for r in runs for x in r["picked_signal"]])),
           "arms_pick_the_same_candidate": float(np.mean([x for r in runs for x in r["picks_agree"]])),
           "seconds": time.time() - t0}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
