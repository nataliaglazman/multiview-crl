"""Stage 241's noise check (rules in causal/stage241/NOTES.md, written before any code or result): the margin m for
R241a, R241b and R241c, from nulls at the real n. Synthetic data only.

Each repeat: n = 1,014 subjects; two target groups of two columns each. A 2-d brain-wide latent S drives every measure;
each target column is S's share (base R2 about .4) plus stage 230/234's own part (target weight .4 on its own latent,
plus unit noise), so the best box reads an own part at R2 about .10. The table: per group, two near-copy columns and
ten other columns shared by both groups, each S plus noise. Under the null the near-copies carry only S, so they are
redundant given the other columns (R241a's null). Three candidate boxes: 0 and 1 carry the targets' own latents
through their own 64-wide mixing and noise, 2 is noise; no box carries S (R241b's null). The whole brain is 64
pure-noise features shared by the candidates (R241c's null).

Targets and reads are stage 241's: honest own parts (core235.honest_targets for the readout's training rows,
core235.base_oof for the held rows) under A (other columns and near-copies) and N (other columns only); the read U is
core235's corrected read; the read C first takes from every feature its least-squares prediction from the definition's
base columns, fitted per outer fold on the fitting rows; the candidate is chosen per outer fold on training-fold scores
(core235.chosen). Per group: R241a B(N,U) - B(A,U), R241b B(A,C) - B(A,U), R241c X(A,C) - B(A,C), each with a paired
bootstrap interval (1,000 resamples). Per repeat: the largest absolute difference among the six whose interval excludes
zero (0 if none). m = max(.02, the 95th percentile of that over the repeats). Amendment A1 (16 Dec, before any
result): m_ab from R241a and R241b's four differences (gains and losses), m_c from R241c's two (gains only), each
max(.02, the 95th percentile); m is still reported.

    python noise241.py OUT.json [--repeats 200] [--jobs 5]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage235"), str(HERE.parent / "stage212"), str(HERE.parent / "stage156")]

N, CANDIDATES, SIGNAL_BOXES, FEATURES, WHOLE, GROUPS, COLS = 1014, 3, 2, 64, 64, 2, 2
TARGET_WEIGHT, SIGNAL = 0.4, 0.8  # stage 230/234's generator
SHARED_DIM, SHARED_VAR = 2, 0.8  # S's share of a target column: .8 / (.8 + 1.16) = .41, the real bases' level
OTHERS, COPIES, BASE_NOISE = 10, 2, 1.0  # base columns: S (unit loadings) plus noise of this SD
RESAMPLES, FLOOR = 1000, 0.02
COMPARISONS = (("R241a", ("B", "N", "U"), ("B", "A", "U")),
               ("R241b", ("B", "A", "C"), ("B", "A", "U")),
               ("R241c", ("X", "A", "C"), ("B", "A", "C")))


def residualized(x, base, tr):
    """x minus its least-squares prediction from base (with an intercept), fitted on rows tr, applied to all rows."""
    b1 = np.column_stack([np.ones(len(base)), base])
    beta, *_ = np.linalg.lstsq(b1[tr], x[tr], rcond=None)
    return x - b1 @ beta


def reads(features, honest, u, splits, base=None):
    """core235.corrected_reads; with base, the features are residualized on it per outer fold first (read C)."""
    import core235 as K
    import crop_gate as G

    m = u.shape[1]
    pred = np.zeros((len(features), m))
    inner = np.zeros((len(splits), m))
    centres = [r.mean(0) for r in honest]
    xa = G.standardized(features) if base is None else None
    for f, (tr, te) in enumerate(splits):
        x = xa if base is None else G.standardized(residualized(features, base, tr))
        pred[te], inner[f] = K.grid_fit(x[tr], honest[f] - centres[f], x[te])
        pred[te] += centres[f]
    mu, sd = u.mean(0), u.std(0)
    return (pred - mu) / np.where(sd > 0, sd, 1.0), inner


def one(seed):
    import core235 as K

    rng = np.random.default_rng([241, seed])
    s = rng.standard_normal((N, SHARED_DIM))
    own = rng.standard_normal((N, GROUPS * COLS))
    load = rng.standard_normal((SHARED_DIM, GROUPS * COLS))
    load *= np.sqrt(SHARED_VAR / (load ** 2).sum(0))
    y = s @ load + TARGET_WEIGHT * own + rng.standard_normal((N, GROUPS * COLS))
    table = lambda k: s @ rng.standard_normal((SHARED_DIM, k)) + BASE_NOISE * rng.standard_normal((N, k))  # noqa: E731
    others = table(OTHERS)
    copies = [table(COPIES) for _ in range(GROUPS)]
    splits = K.outer_splits(N)
    bases = {g: {"A": np.hstack([others, copies[g]]), "N": others} for g in range(GROUPS)}
    gcols = {g: list(range(g * COLS, (g + 1) * COLS)) for g in range(GROUPS)}

    tgt = {}  # per definition: held-out own parts u (all columns), honest training targets per fold, weights
    for d in ("A", "N"):
        u = np.column_stack([K.base_oof(bases[g][d], y[:, gcols[g]], splits) for g in range(GROUPS)])
        hon = [np.column_stack(h) for h in zip(*[K.honest_targets(bases[g][d], y[:, gcols[g]], splits)
                                                for g in range(GROUPS)])]
        tgt[d] = {"u": u, "t": K.standardized_cols(u), "honest": hon}

    boxes = []
    for b in range(CANDIDATES):
        x = rng.standard_normal((N, FEATURES))
        if b < SIGNAL_BOXES:
            x += SIGNAL * own @ rng.standard_normal((own.shape[1], FEATURES))
        boxes.append(x)
    whole = rng.standard_normal((N, WHOLE))
    reps = {"B": boxes, "X": [np.hstack([x, whole]) for x in boxes]}

    needed = {c[1] for c in COMPARISONS} | {c[2] for c in COMPARISONS}
    fam = {}
    for rep, d, rd in needed:
        for g in range(GROUPS):
            base = None if rd == "U" else bases[g][d]
            preds, inners = {}, {}
            for b, x in enumerate(reps[rep]):
                preds[b], inners[b] = reads(x, tgt[d]["honest"], tgt[d]["u"], splits, base)
            ms = gcols[g]
            p, picks = K.chosen(list(range(CANDIDATES)), preds, inners, splits, ms,
                                K.honest_weights(tgt[d]["honest"], ms))
            fam[(rep, d, rd, g)] = (p, picks)

    boot = np.random.default_rng([241, 1, seed])
    idx = [boot.integers(0, N, N) for _ in range(RESAMPLES)]
    res = {"diffs": [], "lo": [], "hi": [], "which": [], "reads": {}, "picked_signal": []}

    def rd_of(key, g, i=None):
        d = key[1]
        ms = gcols[g]
        return K.group_read(tgt[d]["t"], fam[(*key, g)][0], ms, tgt[d]["u"][:, ms].var(0), i)

    for name, x, z in COMPARISONS:
        for g in range(GROUPS):
            draws = [rd_of(x, g, i) - rd_of(z, g, i) for i in idx]
            res["diffs"].append(float(rd_of(x, g) - rd_of(z, g)))
            res["lo"].append(float(np.percentile(draws, 2.5)))
            res["hi"].append(float(np.percentile(draws, 97.5)))
            res["which"].append(f"{name} g{g}")
    for key in needed:
        for g in range(GROUPS):
            res["reads"]["".join(key) + f" g{g}"] = float(rd_of(key, g))
            res["picked_signal"].append(float(np.mean([p < SIGNAL_BOXES for p in fam[(*key, g)][1]])))
    res["base_r2_A"] = [float(1 - tgt["A"]["u"][:, j].var()) for j in range(y.shape[1])]  # u is in standardized units
    called = [abs(d) for d, lo, hi in zip(res["diffs"], res["lo"], res["hi"]) if lo > 0 or hi < 0]
    res["largest_called"] = float(max(called)) if called else 0.0
    ab = [abs(d) for w, d, lo, hi in zip(res["which"], res["diffs"], res["lo"], res["hi"])
          if not w.startswith("R241c") and (lo > 0 or hi < 0)]
    c = [d for w, d, lo in zip(res["which"], res["diffs"], res["lo"]) if w.startswith("R241c") and lo > 0]
    res["largest_called_ab"] = float(max(ab)) if ab else 0.0  # A1: R241a and R241b, gains and losses
    res["largest_gain_c"] = float(max(c)) if c else 0.0  # A1: R241c, gains only (its verdicts use no loss)
    return res


def main(argv=None):
    from joblib import Parallel, delayed

    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args(argv)
    t0 = time.time()
    runs = Parallel(n_jobs=a.jobs)(delayed(one)(s) for s in range(a.repeats))
    largest = np.array([r["largest_called"] for r in runs])
    m = max(FLOOR, float(np.percentile(largest, 95)))  # the margin as first written (one for all six)
    m_ab = max(FLOOR, float(np.percentile([r["largest_called_ab"] for r in runs], 95)))
    m_c = max(FLOOR, float(np.percentile([r["largest_gain_c"] for r in runs], 95)))
    diffs, lo, hi = (np.array([r[k] for r in runs]) for k in ("diffs", "lo", "hi"))
    which = runs[0]["which"]

    def fp(margin):
        return float(np.mean([((d >= margin) & (lw > 0) | (d <= -margin) & (h < 0)).any()
                              for d, lw, h in zip(diffs, lo, hi)]))

    c_idx = [i for i, w in enumerate(which) if w.startswith("R241c")]
    keys = list(runs[0]["reads"])
    out = {"n": N, "repeats": a.repeats, "candidates": CANDIDATES, "signal_boxes": SIGNAL_BOXES,
           "features": FEATURES, "whole": WHOLE, "groups": GROUPS, "others": OTHERS, "copies": COPIES,
           "base_r2_A_median": float(np.median([b for r in runs for b in r["base_r2_A"]])),
           "reads_median": {k: float(np.median([r["reads"][k] for r in runs])) for k in keys},
           "null_diff_mean": {w: float(diffs[:, i].mean()) for i, w in enumerate(which)},
           "null_diff_sd": {w: float(diffs[:, i].std()) for i, w in enumerate(which)},
           "interval_width_median": {w: float(np.median(hi[:, i] - lo[:, i])) for i, w in enumerate(which)},
           "largest_called_p95": float(np.percentile(largest, 95)), "margin_as_first_written": m,
           "margin_ab (A1)": m_ab, "margin_c (A1)": m_c,
           "false_positive_ab_at_m_ab": float(np.mean([r["largest_called_ab"] >= m_ab for r in runs])),
           "false_positive_c_at_m_c": float(np.mean([r["largest_gain_c"] >= m_c for r in runs])),
           "false_positive_at_first_margin": fp(m), "false_positive_at_0.02": fp(FLOOR),
           "null_reads_closed_both_groups (R241c upper end under m)": float(np.mean((hi[:, c_idx] < m).all(1))),
           "signal_box_picked": float(np.mean([x for r in runs for x in r["picked_signal"]])),
           "seconds": time.time() - t0}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
