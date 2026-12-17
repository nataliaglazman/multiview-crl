"""Stage 230's noise check (rules in causal/stage230/NOTES.md, written before any code or result): the margin m for
R230a and R230b, from nulls at the real n. Synthetic data only.

Each repeat: n = 1,014 subjects; two target groups of two columns each, own parts at R2 about .07 from the best box;
BOXES boxes of 64 features, the first carrying both groups' latents, the rest noise. The baseline B and four arms hold
the same information, each with fresh feature noise and a fresh mixing (no true gain). Each set is read as stage 230
reads a box family: score212.fast_reads per box, the box chosen on training folds (score212.chosen), the read weighted
by column variance (score212.read_of). Per arm and group: the gain over B and its paired bootstrap interval (1,000
resamples, as stage 223). Per repeat: the largest gain whose interval lies above zero (0 if none).
m = max(.02, the 95th percentile of that over the repeats). Also reported: the false-positive rate at m, the null
gain's spread and the interval width.

    python noise230.py OUT.json [--repeats 200] [--jobs 14] [--signal 0.8]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage212"), str(HERE.parent / "stage156")]

N, BOXES, FEATURES, ARMS, GROUPS, COLS = 1014, 3, 64, 4, 2, 2
TARGET_WEIGHT = 0.4  # own part's latent share: the best possible R2 is .16 / 1.16 = .138
RESAMPLES, FLOOR = 1000, 0.02


def features(rng, latents, signal):
    """BOXES boxes: box 0 = the latents through a random 64-wide mixing at `signal` plus unit noise; others noise."""
    out = []
    for b in range(BOXES):
        x = rng.standard_normal((N, FEATURES))
        if b == 0:
            x += signal * latents @ rng.standard_normal((latents.shape[1], FEATURES))
        out.append(x)
    return out


def family_reads(boxes, targets, folds, cols):
    import score212 as SC2

    preds, inners = {}, {}
    t = None
    for b, x in enumerate(boxes):
        t, preds[b], inners[b] = SC2.fast_reads(x, targets)
    names = list(range(len(boxes)))
    out = {}
    for g, (ms, w) in cols.items():
        p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
        out[g] = (SC2.read_of(t, p, ms, w), p, picks)
    return t, out


def one(seed, signal):
    import score212 as SC2

    rng = np.random.default_rng(seed)
    latents = rng.standard_normal((N, GROUPS * COLS))
    targets = TARGET_WEIGHT * latents + rng.standard_normal((N, GROUPS * COLS))
    cols = {g: (list(range(g * COLS, (g + 1) * COLS)), targets[:, g * COLS:(g + 1) * COLS].var(0)) for g in range(GROUPS)}
    folds = SC2.folds_of(N)
    sets = [family_reads(features(rng, latents, signal), targets, folds, cols) for _ in range(1 + ARMS)]
    t = sets[0][0]
    boot = np.random.default_rng(230 + seed)
    idx = [boot.integers(0, N, N) for _ in range(RESAMPLES)]
    res = {"base": [sets[0][1][g][0] for g in range(GROUPS)], "gains": [], "lo": [], "hi": [], "picked_signal": []}
    for a in range(1, 1 + ARMS):
        for g in range(GROUPS):
            ms, w = cols[g]
            pa, pb = sets[a][1][g][1], sets[0][1][g][1]
            gain = sets[a][1][g][0] - sets[0][1][g][0]
            draws = [SC2.read_of(t, pa, ms, w, i) - SC2.read_of(t, pb, ms, w, i) for i in idx]
            res["gains"].append(float(gain))
            res["lo"].append(float(np.percentile(draws, 2.5)))
            res["hi"].append(float(np.percentile(draws, 97.5)))
            res["picked_signal"].append(float(np.mean([p == 0 for p in sets[a][1][g][2]])))
    passing = [g for g, lo in zip(res["gains"], res["lo"]) if lo > 0]
    res["largest_passing"] = float(max(passing)) if passing else 0.0
    return res


def main(argv=None):
    from joblib import Parallel, delayed

    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--signal", type=float, default=0.8)
    a = p.parse_args(argv)
    t0 = time.time()
    runs = Parallel(n_jobs=a.jobs)(delayed(one)(s, a.signal) for s in range(a.repeats))
    largest = np.array([r["largest_passing"] for r in runs])
    m = max(FLOOR, float(np.percentile(largest, 95)))
    gains, lo, hi = (np.concatenate([r[k] for r in runs]) for k in ("gains", "lo", "hi"))
    fp_at_m = float(np.mean([any(g >= m and l > 0 for g, l in zip(r["gains"], r["lo"])) for r in runs]))
    fp_at_floor = float(np.mean([any(g >= FLOOR and l > 0 for g, l in zip(r["gains"], r["lo"])) for r in runs]))
    out = {"n": N, "repeats": a.repeats, "boxes": BOXES, "arms": ARMS, "groups": GROUPS, "signal": a.signal,
           "base_read_median": float(np.median([b for r in runs for b in r["base"]])),
           "base_read_p5_p95": [float(np.percentile([b for r in runs for b in r["base"]], q)) for q in (5, 95)],
           "null_gain_sd": float(gains.std()), "null_gain_p95_abs": float(np.percentile(np.abs(gains), 95)),
           "interval_width_median": float(np.median(hi - lo)),
           "largest_passing_p95": float(np.percentile(largest, 95)), "margin": m,
           "false_positive_at_margin": fp_at_m, "false_positive_at_0.02": fp_at_floor,
           "signal_box_picked": float(np.mean([x for r in runs for x in r["picked_signal"]])),
           "seconds": time.time() - t0}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
