"""Stage 313's split (rules in causal/stage313/NOTES.md, written 22 Dec 2026 12:21, before this code or any result): stage
311's split with the fair cut. What other models hold is taken out from BOTH of their scan types, so nothing counts as
missing from a model only because it sits in that model's code for the other scan. The reader, shares, resamples and medians
are stage 311's (split311), unchanged. Shared by the simulation and the scorer.
"""
import itertools

import numpy as np

import split311 as X

COARSE = ("Rstop", "ae512")  # the 2 mm codes: the best contrastive and the best autoencoder


def both(codes, picks):
    """The picked codes, (kind, seed), T1 and FLAIR side by side: (training, new)."""
    return tuple(np.hstack([codes[k][s][i][v] for k, s in picks for v in (0, 1)]) for i in (0, 1))


def after(t, codes, first, coarse, others):
    """The other codes' own share once the 2 mm codes are out, then a second look at all of them together."""
    second = t.step(first["left"], both(codes, others))
    third = t.step(second["left"], both(codes, coarse + others))
    return (second["share"] + third["share"], second["boot"] + third["boot"]), third["left"], [second["hyper"], third["hyper"]]


def with_copy(codes, kind, seeds, v, part, share, tag):
    """The codes, with ``part`` (training, new), turned at random, put into these seeds' codes of ``kind`` for scan type v,
    as ``share`` of each code's variance; standardized on the training people again."""
    out = dict(codes[kind])
    for s in seeds:
        rng = np.random.default_rng([313, *tag, s])
        whole = [a.copy() for a in codes[kind][s]]
        k, u = part[0].shape[1], whole[0].shape[2]
        q = np.linalg.qr(rng.standard_normal((max(k, u), min(k, u))))[0]
        add = [p @ (q if k >= u else q.T) for p in part]
        size = np.sqrt(share / (1 - share) * X.ss(whole[0][v]) / max(X.ss(add[0]), 1e-12))
        whole[0][v], whole[1][v] = X.standardized(whole[0][v] + size * add[0], whole[1][v] + size * add[1])
        out[s] = tuple(whole)
    return {**codes, kind: out}


def target(codes, kind, other, seed, v, labels, counts, coarse=COARSE, narrow=(), control=True, old_cut=False, copies=()):
    """Everything read for one code (one seed, one scan type). codes: kind -> seed -> (training (2, n, units), new (2, m,
    units)), standardized on the training people. Returns (numbers: name -> (share, resamples)), the 'only' part, the grid
    points."""
    rest = [s for s in X.SEEDS if s != seed]
    t = X.Target(tuple(codes[kind][seed][i][v] for i in (0, 1)), labels, counts)
    rough = [(k, s) for k in coarse for s in rest]
    first = t.step(t.z, both(codes, rough))
    held, left, hyper = after(t, codes, first, rough, [(other, s) for s in rest])
    own = [(kind, s) for s in rest]
    only = t.step(left, X.join(codes, own, v))
    cross = t.step(left, X.join(codes, [(*p, "other scan") for p in own], v))
    out = {"coarse": (first["share"], first["boot"]), "other": held, "only": (only["share"], only["boot"]),
           "from_other_scan": (cross["share"], cross["boot"])}
    out["rest"] = tuple(1 - out["coarse"][i] - held[i] - out["only"][i] for i in (0, 1))
    for w in narrow:  # rule 4: the same remainder, from a narrower code's other runs
        q = t.step(left, X.join(codes, [(w, s) for s in rest], v))
        out[f"by_{w}"] = (q["share"], q["boot"])
    if control:  # rule 1: after one run of the other loss, or one more run of its own, how much does a further run add?
        got = {"after_other": [], "after_own": []}
        for a, b in itertools.permutations(rest):
            for name, k in (("after_other", other), ("after_own", kind)):
                _, l, _ = after(t, codes, first, rough, [(k, a)])
                e = t.step(l, X.join(codes, [(kind, b)], v))
                got[name].append((e["share"], e["boot"]))
        for name, pairs in got.items():
            out[name] = (float(np.mean([p[0] for p in pairs])), np.mean([p[1] for p in pairs], 0))
        out["excess"] = tuple(x - y for x, y in zip(out["after_other"], out["after_own"]))
    for r in copies:  # gate P: would the test see this part in the other loss's codes, held at r times the strength it has here?
        c = with_copy(codes, other, rest, v, only["part"], float(np.clip(r * only["share"], 1e-6, .5)), (seed, v))
        _, l, _ = after(t, c, first, rough, [(other, s) for s in rest])
        e = t.step(l, X.join(codes, own, v))
        out[f"only_copy_{r}"] = (e["share"], e["boot"])
    if old_cut:  # stage 311's cut, same scan type only (simulation)
        o = X.others_away(t, codes, v, rough, [(other, s) for s in rest])
        e = t.step(o["left"], X.join(codes, own, v))
        out["only_old_cut"] = (e["share"], e["boot"])
    return out, only["part"], [first["hyper"], *hyper, only["hyper"]]


# --- the rules' words ------------------------------------------------------------------------------------------------


def rule_1(only, lo, excess_lo, f, line):
    if lo <= f:
        return "no"
    if excess_lo <= 0:
        return "not more than another run would miss"
    return "yes" if only >= line else "a trace"


def rule_2(d, lo, hi, margin=.01):
    if abs(d) < margin:
        return "about the same"
    if d > 0:
        return "contrastive" if lo > 0 else "unresolved"
    return "rebuilding" if hi < 0 else "unresolved"


def rule_3(o, lo, hi):
    if o >= .5 and lo > .25:
        return "both scans"
    return "one scan type" if o <= .25 and hi < .5 else "partly"


def rule_4(k, lo, hi):
    if k >= .75 and lo > .5:
        return "keeps it"
    return "loses it" if k <= .25 and hi < .5 else "keeps part"


def gate_p(left):
    """left: strength of the copy -> the share of 'only' that is still there. Returns (would a copy as strong as the
    original have been seen, the faintest copy that takes away at least half, every stronger one included)."""
    seen = None
    for r in sorted(left, reverse=True):
        if left[r] > .5:
            break
        seen = r
    return seen is not None and max(left) == 1, seen


def bound(passes, faintest):
    """What may be said about the other loss's code, given gate P."""
    if not passes:
        return "may hold it as strongly: this test cannot tell"
    return "drops it, or holds it at less than a quarter of the strength" if faintest <= .25 else "holds it more faintly, or drops it"


def ratio(top, bottom):
    """The ratio of two shares, (point, resamples) each, and its interval on the same resamples."""
    safe = np.where(np.abs(bottom[1]) < 1e-6, 1e-6, bottom[1])
    return top[0] / bottom[0], X.interval(top[1] / safe)
