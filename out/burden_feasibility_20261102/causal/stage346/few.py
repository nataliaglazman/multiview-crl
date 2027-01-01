"""Fewer labelled people (rules approved 26 Dec 2026, before this code or any result): how well each model's codes are read when the reader
is fitted on 25 to 710 people. Shared by the practice run (sim_few.py) and the scorer, so the two cannot drift. The reader and the
resampling are stage 336's. Everything the reader sets, scaling included, comes from the picked people alone."""
import numpy as np

import swap336 as W

SIZES = (25, 50, 100, 200, 400, 710)
FEW, DRAWS, DRAW_SEED = (50, 100), 50, 345
LEAD, MORE, SHARE, FLOOR = .02, .02, .05, .02  # question 1's bar, question 3's (new) bar, its first bar (share; dropped, see NOTES.md), and the score below which a size is not read


def picks(n, size, how_many=DRAWS):
    """The random sets of labelled people of one size: the same for every model, run and scan type. A pick's smaller sets lie inside its larger ones."""
    if size == n:
        return [np.arange(n)]
    return [np.random.default_rng([DRAW_SEED, i]).permutation(n)[:size] for i in range(how_many)]


def one_run(train, new, y, y_new, predict, idx, keep, sizes=SIZES, how_many=DRAWS, shuffled=True):
    """train, new: (2 scan types, people, units), every training person labelled with y. Returns {size | "shuffled": (mean R2, its
    resamples)}, averaged over the scan types and the picks, and {(size, scan type): mean R2}."""
    got, views, n = {}, {}, len(y)
    plan = [(size, p, p) for size in sizes for p in picks(n, size, how_many)]
    if shuffled:
        plan.append(("shuffled", np.arange(n), np.random.default_rng(DRAW_SEED).permutation(n)))
    for v in range(2):
        for size, who, labels in plan:
            fit, held = W.scaled(train[v][who], new[v])
            p = predict(fit, held, y[labels])["kernel"][:, keep]
            r2 = float((1 - ((y_new[:, keep] - p) ** 2).sum(0) / ((y_new[:, keep] - y_new[:, keep].mean(0)) ** 2).sum(0)).mean())
            got.setdefault(size, []).append((r2, W.boot_r2(y_new[:, keep], p, idx).mean(1)))
            views.setdefault((size, v), []).append(r2)
    return {k: (float(np.mean([a for a, _ in x])), np.mean([b for _, b in x], 0)) for k, x in got.items()}, {k: float(np.mean(x)) for k, x in views.items()}


def compare(con, auto):
    """con, auto: run -> (point, resamples). Contrastive minus the autoencoder: middle runs, 95% interval, all nine pairs of runs."""
    mid = lambda q, i: np.median([x[i] for x in q.values()], 0)
    return {"point": float(mid(con, 0) - mid(auto, 0)), "interval": W.interval(mid(con, 1) - mid(auto, 1)), "pairs": [float(c[0] - a[0]) for c in con.values() for a in auto.values()]}


def side(g, bar):
    """1: contrastive ahead by the bar, -1: the autoencoder, 0: neither. A bar of 0 asks for any lead."""
    lo, hi = g["interval"]
    if g["point"] >= bar and lo > 0 and min(g["pairs"]) > 0:
        return 1
    if g["point"] <= -bar and hi < 0 and max(g["pairs"]) < 0:
        return -1
    return 0


def one_set(con, auto, sizes=SIZES):
    """Three runs of each model: {run: one_run's scores}. The three questions' differences."""
    at = lambda q, k: {s: r[k] for s, r in q.items()}
    full = sizes[-1]
    share = lambda q, k: {s: (r[k][0] / r[full][0], r[k][1] / r[full][1]) for s, r in q.items()}
    gain = lambda q, k: {s: (r[k][0] - r[full][0], r[k][1] - r[full][1]) for s, r in q.items()}  # its difference is the lead at k minus the lead at full
    mid = lambda q, k: float(np.median([r[k][0] for r in q.values()]))
    return {"lead": {k: compare(at(con, k), at(auto, k)) for k in sizes}, "saved": {k: compare(at(con, k), at(auto, full)) for k in sizes[:-1]},
            "more": {k: compare(gain(con, k), gain(auto, k)) for k in sizes[:-1]},
            "share": {k: compare(share(con, k), share(auto, k)) for k in sizes[:-1]}, "readable": {k: min(mid(con, k), mid(auto, k)) >= FLOOR for k in sizes}}


def read(sets, few=FEW):
    """The rules. sets: the new runs' and the old runs' one_set; a difference counts only in both."""
    both = lambda what, k, bar: (lambda s: s[0] if len(set(s)) == 1 else 0)([side(d[what][k], bar) for d in sets])
    use = [k for k in few if all(d["readable"][k] for d in sets)]
    every = lambda what, bar, want: bool(use) and all(both(what, k, bar) == want for k in use)
    saved = [k for k in sets[0]["saved"] if both("saved", k, 0) == 1]
    out = {"sizes used": use, "1 better": every("lead", LEAD, 1), "2 saved": min(saved) if saved else None, "3 larger": every("more", MORE, 1), "first 3 larger": every("share", SHARE, 1)}
    if not use:
        words = "No claim: neither 50 nor 100 labelled people can be read"
    elif not out["1 better"]:
        words = "No claim about few labelled people"
    elif out["3 larger"]:
        words = "Contrastive's advantage is larger when few people are labelled"
    else:
        words = "Contrastive reads better with few labelled people, as it does with many"
    if use and saved:
        words += f"; contrastive with {min(saved)} labelled people does better than the autoencoder with {SIZES[-1]}"
    return {**out, "words": words}
