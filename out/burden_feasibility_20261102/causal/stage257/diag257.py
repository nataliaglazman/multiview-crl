"""Stage 257, after gate G2 failed again under amendment A4 (18 Dec 12:04, V6's part: the T1 box beside the whole brain,
3.7e-04 on box 214, as before A4). The user: "Run the diagnostic". It reads no verdict and changes no rule.

On G2's box, built exactly as score257.py builds it (the scorer's own part runs up to its gate; this takes the gate's
place and stops there), every feature set:
  - G2's difference as the gate computes it, under the amended check and under the first one (one read_chain call), and
    how much the amended check's difference moves this box's reads;
  - for every set past 1e-9 (or named with --dissect), each fold and measure where the amended check and O differ:
    the setting each takes; how far apart the two settings' training scores are in each code path's own arithmetic, and
    how many settings share the best score; each path's prediction at the other's setting against the other's
    prediction (a different choice, or the same choice computed differently); whether the best training score is that
    of predicting nothing; how near the held people who differ are to their nearest fitting row.
No read, score or gain of any set is written: only differences between the two code paths, counts, settings, ranks and
distances. No row number, no ID.

    python diag257.py nets|codes OUT.json [--dissect SET ...] <score257.py's options for that part, without its OUT>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K
import core254 as C
import core257 as W
import score257 as SC

SHOW, NEAR = 1e-9, 1e-12


class Done(Exception):
    pass


def grid():
    import crop_gate as G

    return list(G.GRID["alpha"]), list(G.GRID["gamma"])


def first_check(x, targets, splits):
    """W held to O's settings as first submitted (07:14): one read_chain call, so ties go to the largest alpha."""
    alphas, gammas = grid()
    return C.read_chain(x, None, {}, targets, splits, gammas=tuple(gammas), alphas=tuple(alphas), scalings=("even",))["B"]


def o_tables(features, targets, splits):
    """core235.reads_folds with every setting kept, by core235.grid_fit's own operations: scores[f] (settings, m) in its
    flat order (alpha outer, gamma inner) and preds[f] (settings, held rows of f, m)."""
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.model_selection import KFold

    import crop_gate as G
    import score212 as SC2

    alphas, gammas = grid()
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


def rc_tables(x, targets, splits):
    """read_chain once per setting, in O's flat order: scores (settings, folds, m), preds (settings, n, m). A setting's
    training score is computed by the same operations as in a call with the whole grid."""
    alphas, gammas = grid()
    runs = [C.read_chain(x, None, {}, targets, splits, gammas=(g,), alphas=(a,), scalings=("even",))["B"]
            for a in alphas for g in gammas]
    return np.stack([r["inner"] for r in runs]), np.stack([r["pred"] for r in runs])


def sq_d(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return np.maximum(d, 0)


def zero_scores(t):
    """The training score of predicting nothing, per measure: KFold(3) of the fitting rows, as both paths score."""
    from sklearn.model_selection import KFold

    s = np.zeros(t.shape[1])
    for _, b in KFold(K.INNER).split(t):
        y = t[b]
        s += (1 - (y ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)) / K.INNER
    return s


def one_set(name, x, lay, dissect, names, check="amended"):
    """One feature set: G2 under both checks; with `dissect`, or when `check` ("amended" or "first") is past 1e-9,
    the cells where that check and O differ."""
    import crop_gate as G

    t0 = time.time()
    centres = [h.mean(0) for h in lay.honest]
    centred = [h - c for h, c in zip(lay.honest, centres)]
    mu, sd = lay.u.mean(0), lay.u.std(0)
    sd = np.where(sd > 0, sd, 1.0)

    def back(pred):
        p = pred.copy()
        for (_, te), c in zip(lay.splits, centres):
            p[te] += c
        return (p - mu) / sd

    def each(p):
        return 1 - ((lay.tu - p) ** 2).mean(0) / lay.tu.var(0)

    o = K.corrected_reads(x, lay.honest, lay.u, lay.splits)[0]
    o_raw, _ = K.reads_folds(x, centred, lay.splits)
    new, old = W.held_to_old(x, centred, lay.splits), first_check(x, centred, lay.splits)
    xs = G.standardized(x)
    var = np.asarray(x, np.float64).var(0)
    d_new, d_old = np.abs(new["pred"] - o_raw) / sd, np.abs(old["pred"] - o_raw) / sd
    held, diff = (new, d_new) if check == "amended" else (old, d_old)
    rep = {"width": int(x.shape[1]), "dtype": str(np.asarray(x).dtype),
           "g2, amended check": float(np.abs(back(new["pred"]) - o).max()),
           "g2, first check": float(np.abs(back(old["pred"]) - o).max()),
           "O from reads_folds against corrected_reads": float(np.abs(back(o_raw) - o).max()),
           "cells past 1e-9 (fold and measure), amended check": int(sum(
               (d_new[te] > SHOW).any(0).sum() for _, te in lay.splits)),
           "cells past 1e-9, first check": int(sum((d_old[te] > SHOW).any(0).sum() for _, te in lay.splits)),
           "largest change of a measure's read on this box, amended check against O": float(
               np.abs(each(back(new["pred"])) - each(o)).max()),
           "change of each group's read on this box, amended check against O": {
               g: float(abs(C.group_read(lay.tu, back(new["pred"]), lay.ms[g], lay.wu[g])
                            - C.group_read(lay.tu, o, lay.ms[g], lay.wu[g]))) for g in SC.GROUPS},
           "column variance before scaling (min, max)": [float(var.min()), float(var.max())],
           "O's scaling against read_chain's": float(np.abs(xs - C.scaled(x, "even")).max())}
    if rep[f"g2, {check} check"] <= SHOW and not dissect:
        rep["seconds"] = round(time.time() - t0)
        return name, rep

    alphas, gammas = grid()
    setting = lambda b: [alphas[b // len(gammas)], gammas[b % len(gammas)]]  # noqa: E731
    o_scores, o_preds = o_tables(x, centred, lay.splits)
    r_scores, r_preds = rc_tables(x, centred, lay.splits)
    first_order = [ai * len(gammas) + gi for ai in reversed(range(len(alphas))) for gi in range(len(gammas))]
    rebuilt = {k: np.zeros_like(o_raw) for k in ("O", "amended", "first")}
    picks = {}
    for f, (_, te) in enumerate(lay.splits):
        for c in range(o_raw.shape[1]):
            bo, bn = int(np.argmax(o_scores[f][:, c])), int(np.argmax(r_scores[:, f, c]))
            bf = first_order[int(np.argmax(r_scores[first_order, f, c]))]
            picks[f, c] = bo, bn, bf
            rebuilt["O"][te, c], rebuilt["amended"][te, c] = o_preds[f][bo, :, c], r_preds[bn, te, c]
            rebuilt["first"][te, c] = r_preds[bf, te, c]
    rep["the tables give each path again, within"] = {
        k: float((np.abs(rebuilt[k] - p) / sd).max()) for k, p in (("O", o_raw), ("amended", new["pred"]),
                                                                  ("first", old["pred"]))}
    rep["check dissected"] = check
    folds, cells = [], []
    for f, (tr, te) in enumerate(lay.splits):
        d = sq_d(xs[te], xs[tr])
        nearest = d.min(1)
        rank = nearest.argsort().argsort() + 1  # 1: the held person nearest to a fitting row
        dt = C.sq_dists(xs[tr])
        np.fill_diagonal(dt, np.inf)
        closest_fit = float(dt.min())
        folds.append({"held people": int(len(te)), "nearest fitting row, squared distance: min": float(nearest.min()),
                      "1st percentile": float(np.percentile(nearest, 1)), "median": float(np.median(nearest)),
                      "typical held-fitting squared distance (median)": float(np.median(d)),
                      "closest pair of fitting rows": closest_fit})
        zero = zero_scores(centred[f])
        for c in range(o_raw.shape[1]):
            dc = diff[te, c]
            if dc.max() <= SHOW:
                continue
            bo, bn, bf = picks[f, c]
            bt = bn if check == "amended" else bf
            so, sr = o_scores[f][:, c], r_scores[:, f, c]
            who = np.flatnonzero(dc > SHOW)
            cells.append({
                "fold": f, "measure": names[c], "largest difference": float(dc.max()),
                "people past 1e-6": int((dc > 1e-6).sum()), "people past 1e-9": int(len(who)),
                "setting (alpha, gamma)": {"O": setting(bo), "amended check": setting(bn), "first check": setting(bf)},
                "score of the check's setting minus O's": {"O's arithmetic": float(so[bt] - so[bo]),
                                                            "read_chain's arithmetic": float(sr[bt] - sr[bo])},
                "settings at the best score exactly": {"O's arithmetic": int((so == so.max()).sum()),
                                                       "read_chain's arithmetic": int((sr == sr.max()).sum())},
                "settings within 1e-12 of the best": {"O's arithmetic": int((so >= so.max() - NEAR).sum()),
                                                      "read_chain's arithmetic": int((sr >= sr.max() - NEAR).sum())},
                "largest score difference between the arithmetics, over the 24 settings": float(np.abs(so - sr).max()),
                "read_chain at O's setting against O": float(np.abs(r_preds[bo, te, c] - o_raw[te, c]).max() / sd[c]),
                "O's code at the check's setting against the check": float(
                    np.abs(o_preds[f][bt, :, c] - held["pred"][te, c]).max() / sd[c]),
                "best training score is that of predicting nothing (within 1e-9)": bool(abs(so[bo] - zero[c]) < 1e-9),
                "largest kernel entry between two fitting rows at O's gamma, the check's gamma": [
                    float(np.exp(-setting(bo)[1] * closest_fit)), float(np.exp(-setting(bt)[1] * closest_fit))],
                "people who differ: rank of their nearest fitting row among the fold's held people": sorted(
                    int(r) for r in rank[who])[:10],
                "people who differ: squared distance to their nearest fitting row": sorted(
                    round(float(v), 2) for v in nearest[who])[:10]})
    rep["folds"], rep["cells"] = folds, sorted(cells, key=lambda x: -x["largest difference"])
    rep["seconds"] = round(time.time() - t0)
    return name, rep


def diagnose(job, kind, tasks, out, dissect):
    from joblib import Parallel, delayed

    ((box, payload),) = tasks(job.same)
    sets = []
    for name, first, seconds, _ in SC.PARTS[kind](*payload):
        for s in (None, *seconds):
            sets.append((s or name, first if s is None else np.hstack([first, seconds[s]])))
    group_of = {j: g for g in SC.GROUPS for j in job.lay.ms[g]}
    names = [f"{group_of.get(j, '?')} {n}" for j, n in enumerate(job.names)]
    job.note(f"diagnostic of G2 on {box}: {len(sets)} feature sets")
    got = Parallel(n_jobs=min(len(sets), job.a.jobs), backend="loky", max_nbytes=None)(
        delayed(one_set)(s, x, job.lay, s in dissect, names) for s, x in sets)
    report = {"stage": SC.STAGE, "diagnostic of": f"gate G2, {kind} part", "box": box, "people": int(len(job.lay.u)),
              "sets": dict(got), "seconds": round(time.time() - job.t0)}
    text = json.dumps(report, indent=1)
    if "_S_" in text:
        raise SystemExit("an ID-like string in the diagnostic; nothing written")
    Path(out).write_text(text + "\n")
    for s, r in report["sets"].items():
        cells = r["cells past 1e-9 (fold and measure), amended check"]
        print(f"{s:28s} G2 amended {r['g2, amended check']:.1e}, first {r['g2, first check']:.1e}; cells past 1e-9 "
              f"{cells} (first {r['cells past 1e-9, first check']})", flush=True)
        for c in r.get("cells", [])[:6]:
            st = c["setting (alpha, gamma)"]
            print(f"    fold {c['fold']} {c['measure']}: {c['largest difference']:.1e} ({c['people past 1e-6']} people "
                  f"past 1e-6); settings O {st['O']}, amended {st['amended check']}, first {st['first check']}",
                  flush=True)
    job.note(f"diagnostic written: {out}")
    raise Done()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=("codes", "nets"))
    p.add_argument("out")
    p.add_argument("--dissect", nargs="*", default=[])
    a, rest = p.parse_known_args(argv)
    scorer_out = Path(a.out).with_suffix(".scorer.json")  # written only if the scorer stops before its gate
    for path in (Path(a.out), scorer_out):
        if path.exists():
            raise SystemExit(f"{path} already exists")
    SC.Job.gate = lambda job, kind, tasks: diagnose(job, kind, tasks, a.out, set(a.dissect))
    try:
        SC.main([a.kind, str(scorer_out), *rest])
    except Done:
        return 0
    raise SystemExit("the scorer did not reach its gate")


if __name__ == "__main__":
    sys.exit(main())
