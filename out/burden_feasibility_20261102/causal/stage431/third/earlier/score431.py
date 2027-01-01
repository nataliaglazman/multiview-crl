"""Stage 431, the scoring (rules: causal/stage431/NOTES.md). People, folds, draws and R2 are stage 425's (score425.py, imported). Nothing is trained.
Third version (29 Dec, NOTES_third.md): the study means are taken out again after the far values are cut, so that the corrected formula fits. Second version (NOTES_second.md): the penalty's left-out errors count the study means that were taken out. The first version did not, and with more numbers than people the smallest penalty then always looked best.

  python score431.py read O --adni A --jobs J       # every set's readings -> O/parts; check C1 first
  python score431.py bias O --adni A --jobs J       # bias left with the 8 mm layer -> O/bias
  python score431.py result O --adni A              # result.json, rule.txt, measures.csv, draws.npz: group results only

O/people.npz is a link to stage 425's; O/layers/{c,a,u}{seed}.npz come from export431.py; the code with small matches from stage 425. A set is named FORM_NET[_T1|_FLAIR|_old]; "old" is
stage 425's own penalty grid. Files with one row a person stay in O on the cluster.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

import score425 as S

KINDS = {"c": "contrastive", "a": "autoencoder", "u": "untrained"}
FORMS = {"p8": "8 mm layer", "p4": "4 mm layer", "last": "last layer", "code": "codes"}
SEEDS, put = S.SEEDS, S.put
WIDE = tuple(np.logspace(-7, 5, 25))
RATIOS = np.r_[0, 1 / (1 + np.logspace(3, -3, 13)), 1]  # the share of the first part, once both are of one size
LEAD, KEEP, MIXED, MIXED_LOW, FLOOR = .03, 1e-6, .01, -.05, .5
GATE = [f"code_{k}{s}_old" for k in "ca" for s in SEEDS]
SETS = ["p8_mix"] + [f"{f}_{k}{s}" for f in FORMS for k in KINDS for s in SEEDS] + [f"{f}_{k}{s}_{v}" for f in ("p8", "code") for k in KINDS for s in SEEDS for v in ("T1", "FLAIR")]
BIASED = [f"p8_{k}{s}" for k in KINDS for s in SEEDS]


def load(O, A, name):
    """The numbers (2, people, columns) of a set for the people of people.npz, in their order."""
    form, net = name.split("_")[:2]
    p = S.People(O)
    if net[0] == "n":
        S_O = A / "stage425"
        x = S.load(S_O, net)
    else:
        with np.load(O / f"layers/{'c42' if net == 'mix' else net}.npz") as d:
            if not (np.array_equal(d["rows"], p.rows) and np.array_equal(d["study"], p.study) and str(d["who_file"]) == p.who_file):
                raise SystemExit(f"C0 FAILS: {name} and the volumes are not of the same people")
            x = d[form]
    want = {"code": 512, "last": 13824, "p4": 8192, "p8": 16384}[form]
    if x.shape != (2, len(p.study), want) or not np.isfinite(x).all() or np.array_equal(x[0], x[1]):
        raise SystemExit(f"C0 FAILS: {name} is {x.shape}, not finite, or the same for both scans")
    if net == "mix":
        r, order = np.random.default_rng([425, 2]), np.arange(x.shape[1])
        for k in np.unique(p.study):
            i = np.flatnonzero(p.study == k)
            order[i] = r.permutation(i)
        x = x[:, order]
    return x


def product(p, x, fit):
    """Products between people of one scan's numbers, each study's mean out, scaled on the fitting people; and how many numbers they count for."""
    import read384 as Q

    z, very_long = S.without(p.where, x.astype(np.float64), fit), x.shape[1] > Q.LONG
    if very_long:  # stage 406's treatment
        sd = z[fit].std(0)
        on = sd > Q.FLAT
        z = Q.tidy((z[:, on] - z[fit][:, on].mean(0)) / sd[on])
        z = S.without(p.where, Q.tidy((z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)), fit)  # the cuts bring back a little of each study's mean
    else:
        z = z / (z[fit].std(0) + 1e-12)
    k = z @ z.T
    return (k * (Q.SHORT / z.shape[1]), Q.SHORT) if very_long else (k, z.shape[1])


def own_share(p, fit):
    """How much each fitting person's own value weighs in the study mean that was taken out."""
    return (p.where[fit] / np.maximum(p.where[fit].sum(0), 1)).max(1)


def two_steps(kern, y, penalties):
    """score260.kprime_columns with one change: the straight line's left-out errors count the study means (kern.own). The curved step is unchanged."""
    x, x_new = kern.design_train[:, 1:], kern.design_test[:, 1:]
    s = (x**2).sum(0)  # the design's columns are at right angles
    u, mean = x / np.sqrt(s), y.mean(0)
    proj = u.T @ (y - mean)
    errors = []
    for a in penalties:
        h = s / (s + a)
        errors.append((((y - mean - u @ (h[:, None] * proj)) / (1 - kern.own - u**2 @ h)[:, None]) ** 2).sum(0))
    first = np.asarray(penalties, dtype=float)[np.argmin(errors, 0)]
    coef = np.sqrt(s)[:, None] * proj / (s[:, None] + first)
    out, rest = mean + x_new @ coef, y - mean - x @ coef
    settings, errors = [], []
    for g, (lam, vec, _) in kern.kernels.items():
        across, sq = vec.T @ rest, vec**2
        for a in kern.alphas:
            h = lam / (lam + a)
            settings.append((g, a))
            errors.append((((rest - vec @ (h[:, None] * across)) / (1 - sq @ h)[:, None]) ** 2).sum(0))
    best = np.argmin(np.array(errors), axis=0)
    for i in np.unique(best):
        cols, (g, a) = np.where(best == i)[0], settings[i]
        lam, vec, new = kern.kernels[g]
        out[:, cols] += new @ (vec @ ((vec.T @ rest[:, cols]) / (lam + a)[:, None]))
    return out, best, first


def kernels(p, x, views=(0, 1)):
    import read384 as Q
    import score260

    for fit, out in p.folds:
        both = [product(p, x[v], fit) for v in views]
        kern = Q.kernel_of(sum(k for k, _ in both), sum(w for _, w in both), fit, out, score260.GRIDS["wide"])
        kern.own = own_share(p, fit)
        yield fit, out, kern


def targets(p, fit):
    t = S.without(p.base, p.y, fit)
    return t / t[fit].std(0)


def read(O, A, name):
    import score260

    path = O / f"parts/{name}.npz"
    if path.exists():
        return
    t0, p, tail = time.time(), S.People(O), name.split("_")[2:]
    ridge = score260.GRIDS["wide"]["ridge"] if tail == ["old"] else WIDE
    y, pred, line = (np.zeros(p.y.shape) for _ in range(3))
    ends = np.zeros(2)
    for fit, out, kern in kernels(p, load(O, A, name), {"T1": (0,), "FLAIR": (1,)}.get(tail[0] if tail else "", (0, 1))):
        t = targets(p, fit)
        pred[out], _, first = (score260.kprime_columns if tail == ["old"] else two_steps)(kern, t[fit], ridge)
        x = kern.design_train[:, 1:]
        line[out] = kern.design_test[:, 1:] @ ((x.T @ t[fit]) / ((x**2).sum(0)[:, None] + first))
        ends += [np.isclose(first, ridge[0]).mean() / 5, np.isclose(first, ridge[-1]).mean() / 5]
        y[out] = t[out]
    put(path, all=1 - S.share(p, y, pred), line=1 - S.share(p, y, line), ends=ends, **{f"study{k}": 1 - S.share(p, y, pred, k) for k in np.unique(p.study)})
    print(f"READ {name}: {time.time() - t0:.0f} s", flush=True)


def older(O, A, code):
    """Described: stage 425's codes, each study read by a reader fitted on the other three, and the usual five folds; stage 425's grid; penalties chosen the first way and the corrected way."""
    import score260

    path = O / f"older/{code}.npz"
    if path.exists():
        return
    t0, p, x, grid, every = time.time(), S.People(O), S.load(A / "stage425", code), score260.GRIDS["wide"], np.arange(len(S.People(O).study))
    keep = {}
    away = [(np.flatnonzero(p.study != k), np.flatnonzero(p.study == k)) for k in np.unique(p.study)]
    for name, parts in (("unseen", away), ("all", None)):
        y, pred, low = np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in ("before", "after")}, {w: [] for w in ("before", "after")}
        for fit, out, kern in S.kernels(p, x, parts):
            t = S.without(p.base, p.y, fit)
            if parts:
                t = S.without(p.where, t, every)
            t = t / t[fit].std(0)
            kern.own, y[out] = own_share(p, fit), t[out]
            for w, step in (("before", score260.kprime_columns), ("after", two_steps)):
                pred[w][out], _, first = step(kern, t[fit], grid["ridge"])
                low[w].append(np.isclose(first, grid["ridge"][0]).mean())
        for w in pred:
            if parts:
                keep |= {f"unseen{k}_{w}": 1 - S.share(p, y, pred[w], k) for k in np.unique(p.study)} | {f"unseen{k}_{w}_low": low[w][i] for i, k in enumerate(np.unique(p.study))}
            else:
                keep |= {f"all_{w}": 1 - S.share(p, y, pred[w]), f"all_{w}_low": np.mean(low[w])}
    put(path, **keep)
    print(f"OLDER {code}: {time.time() - t0:.0f} s", flush=True)


def older_result(O, A, p, main):
    """Lines and numbers of `older`; stops if the first way does not give stage 425's saved readings."""
    d, first = ({c: np.load(f(c)) for c in S.CODES} for f in (lambda c: O / f"older/{c}.npz", lambda c: A / f"stage425/parts/{c}.npz"))
    keys = [f"unseen{k}" for k in np.unique(p.study)] + ["all"]
    far = max(float(np.abs(d[c][f"{k}_before"] - first[c][k]).max()) for c in S.CODES for k in keys)
    if not far <= KEEP:
        raise SystemExit(f"C5 FAILS: stage 425's readings of whole studies come back only within {far:.1e}")
    of = lambda kind, key: np.stack([d[f"{kind}{s}"][key] @ main for s in SEEDS])
    name = lambda k: "five folds" if k == "all" else f"{S.STUDIES[int(k[6:])]} left out, {int((p.study != int(k[6:])).sum())} people fit"
    out = {"largest distance to stage 425": far, "reads": {}, "leads": {}, "smallest penalty": {}}
    for k in keys:
        for w in ("before", "after"):
            out["reads"] |= {f"{name(k)}; {S.KINDS[x]}; {w}": S.ends(of(x, f"{k}_{w}")) + [of(x, f"{k}_{w}")[:, 0].tolist()] for x in S.KINDS}
            out["leads"] |= {f"{name(k)}; n minus {x}; {w}": S.ends(of("n", f"{k}_{w}") - of(x, f"{k}_{w}")) + [(of("n", f"{k}_{w}") - of(x, f"{k}_{w}"))[:, 0].tolist()] for x in "acr"}
            out["smallest penalty"] |= {f"{name(k)}; {S.KINDS[x]}; {w}": float(np.mean([d[f"{x}{s}"][f"{k}_{w}_low"] for s in SEEDS])) for x in S.KINDS}
    move = {S.KINDS[x]: float((of(x, "all_after") - of(x, "all_before"))[:, 0].mean()) for x in S.KINDS}
    out["five folds, corrected minus first"] = move
    lines = [f"stage 425, {a}, {k}: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]" for a in ("reads", "leads") for k, x in out[a].items()] + [f"stage 425, smallest penalty, {k}: {x:.3f}" for k, x in out["smallest penalty"].items()]
    return out, lines + [f"stage 425, five folds, {k}, corrected minus first: {x:+.4f}" + (" MOVES BY MORE THAN .003" if abs(x) > .003 else "") for k, x in move.items()] + [f"stage 425's saved readings come back within {far:.1e}"]


def together(O, A, seed):
    """Described: the 8 mm layer of the usual network and the code with small matches; a straight line with a penalty for each part."""
    path = O / f"parts/together_{seed}.npz"
    if path.exists():
        return
    t0, p = time.time(), S.People(O)
    parts = [load(O, A, f"p8_c{seed}"), load(O, A, f"code_n{seed}")]
    y, pred, picked = np.zeros(p.y.shape), {k: np.zeros(p.y.shape) for k in ("inside", "code", "both")}, []
    for fit, out in p.folds:
        t, k = targets(p, fit), []
        for x in parts:
            q = sum(product(p, x[v], fit)[0] for v in (0, 1))
            k.append(q / np.diag(q)[fit].mean())
        mean = t[fit].mean(0)
        z, errors, guesses = t[fit] - mean, [], []
        for w in RATIOS:
            q = w * k[0] + (1 - w) * k[1]
            lam, u = np.linalg.eigh(q[np.ix_(fit, fit)])
            lam, proj, across, sq = np.maximum(lam, 0), u.T @ z, q[np.ix_(out, fit)] @ u, u**2
            for a in np.array(WIDE) / 1024:  # both scans' numbers count 1,024 in the reader; here the products are of size 1
                h = lam / (lam + a)
                errors.append((((z - u @ (h[:, None] * proj)) / (1 - own_share(p, fit) - sq @ h)[:, None]) ** 2).sum(0))
                guesses.append(mean + across @ (proj / (lam + a)[:, None]))
        errors, guesses, m = np.array(errors), np.array(guesses), len(WIDE)
        for key, on in (("inside", slice(-m, None)), ("code", slice(0, m)), ("both", slice(None))):
            best = errors[on].argmin(0)
            pred[key][out] = guesses[on][best, :, np.arange(t.shape[1])].T
            if key == "both":
                picked.append(RATIOS[best // m])
        y[out] = t[out]
    put(path, share=np.mean(picked, 0), **{k: 1 - S.share(p, y, x) for k, x in pred.items()})
    print(f"READ together {seed}: {time.time() - t0:.0f} s", flush=True)


def bias(O, A, name):
    """score425.bias as it is, with these kernels and these numbers."""
    import score260

    k_of, l_of, steps = S.kernels, S.load, score260.kprime_columns
    score260.kprime_columns = two_steps  # fold_fits reads it from there; the grid stays stage 425's
    S.kernels, S.load = lambda p, x, parts=None: kernels(p, x), lambda _, n: load(O, A, n)
    try:
        S.bias(O, name)
    finally:
        S.kernels, S.load, score260.kprime_columns = k_of, l_of, steps


def result(O, A):
    p, over, ends = S.People(O), S.over_pairs, S.ends
    g = S.weights(p)
    main, old = g["both kinds"], A / "stage425"
    parts = {n: np.load(O / f"parts/{n}.npz") for n in (*SETS, *GATE)}
    both = {s: np.load(O / f"parts/together_{s}.npz") for s in SEEDS}
    left = {n: np.load(O / f"bias/{n}.npz") for n in BIASED} | {f"code_{k}{s}": np.load(old / f"bias/{k}{s}.npz") for k in "ca" for s in SEEDS}
    for x in (*parts.values(), *both.values(), *left.values()):
        if not all(np.isfinite(x[k]).all() for k in x.files):
            raise SystemExit("C3 FAILS: not finite")
    if max(np.abs(x["nothing"] - left["code_c42"]["nothing"]).max() for x in left.values()) > 1e-9:
        raise SystemExit("C3 FAILS: the sets met other made-up studies")
    r = lambda form, kind, w=main, key="all", tail="": np.stack([parts[f"{form}_{kind}{s}{tail}"][key] @ w for s in SEEDS])
    b = lambda form, kind, how="gentler", w=main: np.stack([left[f"{form}_{kind}{s}"][how] @ w for s in SEEDS])
    lead = {f: r(f, "c") - r(f, "a") for f in FORMS}
    gaps = {"inside, contrastive minus autoencoder": lead["p8"], "inside, contrastive minus untrained": r("p8", "c") - r("p8", "u"), "codes, contrastive minus autoencoder": lead["code"], "lead inside minus lead of the codes": lead["p8"] - lead["code"]}
    v, pair = {k: ends(x) for k, x in gaps.items()}, {k: x[:, 0].tolist() for k, x in gaps.items()}
    ok = lambda k: v[k][0] >= LEAD and v[k][1] > 0 and min(pair[k]) > 0
    one, two, _, four = gaps
    rule1 = ok(one) and ok(two)
    rule2 = rule1 and v[four][0] > 0 and v[four][1] > 0
    mix = float(parts["p8_mix"]["all"][0] @ main)
    if not MIXED_LOW <= mix <= MIXED:
        raise SystemExit(f"C2 FAILS: the numbers of other people read {mix:.3f}")
    low = max(float(np.mean([parts[f"p8_{k}{s}"]["ends"][0] for s in SEEDS])) for k in KINDS)
    word = {"rule 1, THE NETWORKS LEAD IN NEW PEOPLE": "HOLDS" if rule1 else "NOT CONFIRMED", "rule 2, THE CODE HIDES IT": "HOLDS" if rule2 else "NOT CONFIRMED"}
    f3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    names = {"both kinds": main, **{k: g[k] for k in S.GROUPS}, **{k: w for k, w in g.items() if k not in ("both kinds", *S.GROUPS)}}
    out = {"people": len(p.study), "measures": len(p.names), "answers": word, "gaps": v, "pairs": pair, "exchanged people read": mix, "largest distance to stage 425's readings": json.loads((O / "gate.json").read_text())["far"]}
    out["readings"] = {f"{FORMS[f]}; {KINDS[k]}; {n}": ends(r(f, k, w)) + [r(f, k, w)[:, 0].tolist()] for f in FORMS for k in KINDS for n, w in names.items()}
    out["readings"] |= {f"{FORMS[f]}, {t} alone; {KINDS[k]}": ends(r(f, k, tail=f"_{t}")) for f in ("p8", "code") for k in KINDS for t in ("T1", "FLAIR")}
    out["readings"] |= {f"{FORMS[f]}, straight line alone; {KINDS[k]}": ends(r(f, k, key="line")) for f in FORMS for k in KINDS}
    pairs = (("c", "a"), ("c", "u"), ("a", "u"))
    lab = lambda x, y: f"{KINDS[x]} minus {KINDS[y]}"
    out["leads"] = {f"{FORMS[f]}; {lab(x, y)}; {n}": ends(r(f, x, w) - r(f, y, w)) + [(r(f, x, w) - r(f, y, w))[:, 0].tolist()] for f in FORMS for x, y in pairs for n, w in names.items()}
    out["leads"] |= {f"{FORMS[f]}, {t} alone; {lab(x, y)}": ends(r(f, x, tail=f"_{t}") - r(f, y, tail=f"_{t}")) for f in ("p8", "code") for x, y in pairs for t in ("T1", "FLAIR")}
    out["leads"] |= {f"{FORMS[f]}, straight line alone; {lab(x, y)}": ends(r(f, x, key="line") - r(f, y, key="line")) for f in FORMS for x, y in pairs}
    out["by study"] = {f"{FORMS[f]}; {S.STUDIES[k]}; {lab(x, y)}": ends(r(f, x, key=f"study{k}") - r(f, y, key=f"study{k}")) for f in ("p8", "code") for k in np.unique(p.study) for x, y in pairs}
    t = {k: np.stack([both[s][k] @ main for s in SEEDS]) for k in ("inside", "code", "both")}
    out["together"] = {k: ends(x) for k, x in t.items()} | {"both minus the code with small matches": ends(t["both"] - t["code"]), "both minus the inside of the usual network": ends(t["both"] - t["inside"]), "share given to the inside, middle volume": float(np.median([both[s]["share"] for s in SEEDS]))}
    sets = [("p8", k) for k in KINDS] + [("code", k) for k in "ca"]
    out["bias"] = {f"{FORMS[f]}; {KINDS[k]}; {how}": ends(b(f, k, how)) + [b(f, k, how)[:, 0].tolist()] for f, k in sets for how in ("gentler", "usual")} | {"nothing adjusted": float(left["code_c42"]["nothing"][0] @ main)}
    out["less bias"] = {f"{FORMS[f]}; contrastive against {KINDS[k]}; {how}": ends(b(f, k, how) - b(f, "c", how)) + [(b(f, k, how) - b(f, "c", how))[:, 0].tolist()] for f, k in (("p8", "a"), ("p8", "u"), ("code", "a")) for how in ("gentler", "usual")}
    out["penalty at an end of its grid, smallest and largest"] = {f"{FORMS[f]}; {KINDS[k]}": np.mean([parts[f"{f}_{k}{s}"]["ends"] for s in SEEDS], 0).round(4).tolist() for f in FORMS for k in KINDS}
    out["codes with stage 425's grid"] = {KINDS[k]: float(r("code", k, tail="_old")[:, 0].mean()) for k in "ca"}
    lines = [f"{k}: {x}" for k, x in word.items()] + [f"{k}: {f3(v[k])}; pairs " + " ".join(f"{q:+.4f}" for q in pair[k]) for k in v] + [f"people {out['people']}, volumes {out['measures']}; exchanged people read {mix:.4f}; stage 425's readings come back within {out['largest distance to stage 425' + chr(39) + 's readings']:.1e}"]
    for part in ("readings", "leads", "by study", "together", "bias", "less bias"):
        lines += [f"{part}, {k}: " + (f3(x) if isinstance(x, list) else f"{x:.4f}") for k, x in out[part].items()]
    lines += [f"penalty at the smallest, largest of its grid, {k}: {x[0]:.3f}, {x[1]:.3f}" for k, x in out["penalty at an end of its grid, smallest and largest"].items()] + [f"codes with stage 425's grid, {k}: {x:.4f}" for k, x in out["codes with stage 425's grid"].items()]
    out["stage 425 again"], more = older_result(O, A, p, main)
    lines.append(f"C4, smallest penalty in the 8 mm readings, highest of the three kinds: {low:.2f}" + (" LOOK AT THIS: rely on the penalties chosen on people kept apart (recount.log)" if low > FLOOR else ""))
    lines += more
    head = ["GIF volume", "kind"] + [f"{'inside' if f == 'p8' else 'code'} {KINDS[k]}" for f in ("p8", "code") for k in KINDS]
    cols = [np.mean([parts[f"{f}_{k}{s}"]["all"][0] for s in SEEDS], 0) for f in ("p8", "code") for k in KINDS]
    with open(O / "measures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([n, k, *(f"{c[i]:.4f}" for c in cols)] for i, (n, k) in enumerate(zip(p.names, p.kind)))
    put(O / "draws.npz", **{f"{f}_{k}": r(f, k) for f in FORMS for k in KINDS})  # means over the volumes; no person
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)
    return out


def main():
    import score431 as me  # so that workers load these functions by name
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("read", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    O, A = a.o, a.adni
    if a.cmd == "result":
        return me.result(O, A)
    if a.cmd == "bias":
        Parallel(n_jobs=a.jobs)(delayed(me.bias)(O, A, n) for n in BIASED)
        return
    link = O / "people.npz"
    if not link.exists():
        link.symlink_to((A / "stage425/people.npz").resolve())
    Parallel(n_jobs=a.jobs)(delayed(me.read)(O, A, n) for n in GATE)
    far = max(float(np.abs(np.load(O / f"parts/{n}.npz")["all"] - np.load(A / f"stage425/parts/{n.split('_')[1]}.npz")["all"]).max()) for n in GATE)
    (O / "gate.json").write_text(json.dumps({"far": far}))
    if not far <= KEEP:
        raise SystemExit(f"C1 FAILS: stage 425's readings come back only within {far:.1e}")
    print(f"C1 passes: {far:.1e}", flush=True)
    Parallel(n_jobs=a.jobs)(delayed(me.read)(O, A, n) for n in SETS)
    mix = float(np.load(O / "parts/p8_mix.npz")["all"][0] @ S.weights(S.People(O))["both kinds"])
    if not MIXED_LOW <= mix <= MIXED:
        raise SystemExit(f"C2 FAILS: the numbers of other people read {mix:+.3f}")
    print(f"C2 passes: the numbers of other people read {mix:+.4f}", flush=True)
    Parallel(n_jobs=a.jobs)(delayed(me.together)(O, A, s) for s in SEEDS)
    Parallel(n_jobs=a.jobs)(delayed(me.older)(O, A, c) for c in S.CODES)
    print("READ DONE", flush=True)


if __name__ == "__main__":
    main()
