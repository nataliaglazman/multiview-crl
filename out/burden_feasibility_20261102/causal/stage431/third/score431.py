"""Stage 431, the scoring, third version (rules: causal/stage431/NOTES.md; what is new: third/NOTES_third.md). People, folds, draws and R2 are stage 425's (score425.py, imported). Nothing is trained.
Study means are taken out of the numbers as the very last step. Every reading is made twice: with the straight line's penalty chosen by the exact left-out formula (which counts those means), and chosen on people kept apart.

  python score431.py read O --adni A --jobs J       # readings -> O/parts; three networks and the exchanged people first; O/way.json: which of the two ways the verdicts use
  python score431.py result O --adni A              # result.json, rule.txt, measures.csv, draws.npz: group results only
  python score431.py bias O --adni A --jobs J       # bias left with the 8 mm layer -> O/bias
  python score431.py biasresult O --adni A          # bias.json, bias.txt
  python score431.py older O --adni A --jobs J      # stage 425's codes, each study read by the other three -> older.json, older.txt; needs nothing of the above

O/people.npz is a link to stage 425's; O/layers/{c,a,u}{seed}.npz come from export431.py; the code with small matches from stage 425. A set is named FORM_NET[_T1|_FLAIR|_old]; "old" is
stage 425's own reader. Files with one row a person stay in O on the cluster.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import score425 as S

KINDS = {"c": "contrastive", "a": "autoencoder", "u": "untrained"}
FORMS = {"p8": "8 mm layer", "p4": "4 mm layer", "last": "last layer", "code": "codes"}
SEEDS, put = S.SEEDS, S.put
WIDE = tuple(np.logspace(-7, 5, 25))
RATIOS = np.r_[0, 1 / (1 + np.logspace(3, -3, 13)), 1]  # the share of the first part, once both are of one size
LEAD, KEEP, MIXED, MIXED_LOW, APART, SECOND = .03, 1e-6, .01, -.05, .015, .015
WAYS = {"left out": "", "kept apart": "kept_"}  # how the straight line's penalty is chosen, and the names of its readings
FIRST = ["p8_c42", "p8_a42", "p8_u42", "p8_mix"]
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
    """Products between people of one scan's numbers, scaled on the fitting people, each study's mean out last of all; how many numbers they count for; the largest study mean left among the fitting people."""
    import read384 as Q

    z, very_long = S.without(p.where, x.astype(np.float64), fit), x.shape[1] > Q.LONG
    if very_long:  # stage 406's treatment
        sd = z[fit].std(0)
        on = sd > Q.FLAT
        z = Q.tidy((z[:, on] - z[fit][:, on].mean(0)) / sd[on])
        z = Q.tidy((z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12))
    else:
        z = z / (z[fit].std(0) + 1e-12)
    z = S.without(p.where, z, fit)  # last: the cuts bring back a little of each study's mean, and the left-out formula counts on none
    left = float(np.abs((p.where[fit].T @ z[fit]) / p.where[fit].sum(0)[:, None]).max())
    k = z @ z.T
    return (k * (Q.SHORT / z.shape[1]), Q.SHORT, left) if very_long else (k, z.shape[1], left)


def own_share(p, fit):
    """How much each fitting person's own value weighs in the study mean that was taken out."""
    return (p.where[fit] / np.maximum(p.where[fit].sum(0), 1)).max(1)


def left_out(kern, z, penalties):
    """Exact left-out errors of the straight line, (penalties, volumes); the smallest denominator over people and penalties is kept in kern.low (it must be above 0)."""
    x = kern.design_train[:, 1:]
    s = (x**2).sum(0)  # the design's columns are at right angles
    u = x / np.sqrt(s)
    proj, sq, errors = u.T @ z, u**2, []
    for a in penalties:
        h = s / (s + a)
        under = 1 - kern.own - sq @ h
        kern.low = float(np.minimum(getattr(kern, "low", np.inf), under.min()))
        errors.append((((z - u @ (h[:, None] * proj)) / under[:, None]) ** 2).sum(0))
    return np.array(errors)


def halves(k_ff, where):
    """The fitting people in five parts: for each part the others' eigenvectors and the products with the part, study means learned from the others."""
    part, out = np.random.default_rng([431, len(k_ff)]).permutation(len(k_ff)) % 5, []
    for j in range(5):
        a, b = np.flatnonzero(part != j), np.flatnonzero(part == j)
        rest = where[a] / np.maximum(where[a].sum(0), 1)  # (a study that is left out as a whole has nobody here) a study's mean over the others: rest.T @ values[a]
        half = k_ff[:, a] - (k_ff[:, a] @ rest) @ where[a].T  # products with the others, their study means out
        full = half - where @ (rest.T @ half[a])
        lam, u = np.linalg.eigh((full[a] + full[a].T) / 2)
        out.append((a, b, rest, np.maximum(lam, 0), u, full[b] @ u))
    return out


def kept_apart(parts, where, z, penalties):
    """Errors of the straight line on people kept apart, (penalties, volumes)."""
    total = 0
    for a, b, rest, lam, u, across in parts:
        mean = rest.T @ z[a]
        proj, goal = u.T @ (z[a] - where[a] @ mean), z[b] - where[b] @ mean
        total = total + np.array([((goal - across @ (proj / (lam + q)[:, None])) ** 2).sum(0) for q in penalties])
    return total


def pick(kern, y, penalties, way):
    z = y - y.mean(0)
    if way == "left out":
        errors = left_out(kern, z, penalties)
    else:
        if not hasattr(kern, "parts"):
            x = kern.design_train[:, 1:]
            kern.parts = halves(x @ x.T, kern.where)
        errors = kept_apart(kern.parts, kern.where, z, penalties)
    if not np.isfinite(errors).all():
        raise RuntimeError(f"ASSERT ERRORS FINITE fails, penalty chosen {way}")
    return np.asarray(penalties, dtype=float)[np.argmin(errors, 0)]


def two_steps(kern, y, penalties):
    """score260.kprime_columns with one change: how the straight line's penalty is chosen (kern.way). The curved step is unchanged."""
    first = pick(kern, y, penalties, kern.way)
    x, x_new, mean = kern.design_train[:, 1:], kern.design_test[:, 1:], y.mean(0)
    coef = (x.T @ (y - mean)) / ((x**2).sum(0)[:, None] + first)
    kern.line = mean + x_new @ coef
    out, rest = kern.line.copy(), y - mean - x @ coef
    settings, errors = [], []
    for g, (lam, vec, _) in kern.kernels.items():
        across, sq = vec.T @ rest, vec**2
        for a in kern.alphas:
            h = lam / (lam + a)
            settings.append((g, a))
            errors.append((((rest - vec @ (h[:, None] * across)) / (1 - sq @ h)[:, None]) ** 2).sum(0))
    if not np.isfinite(errors).all():
        raise RuntimeError("ASSERT ERRORS FINITE fails, curved step")
    best = np.argmin(np.array(errors), axis=0)
    for i in np.unique(best):
        cols, (g, a) = np.where(best == i)[0], settings[i]
        lam, vec, new = kern.kernels[g]
        out[:, cols] += new @ (vec @ ((vec.T @ rest[:, cols]) / (lam + a)[:, None]))
    return out, best, first


def ready(kern, p, fit, left, way="left out"):
    kern.own, kern.where, kern.left, kern.way = own_share(p, fit), p.where[fit], left, way
    return kern


def kernels(p, x, views=(0, 1), way="left out"):
    import read384 as Q
    import score260

    for fit, out in p.folds:
        both = [product(p, x[v], fit) for v in views]
        kern = Q.kernel_of(sum(b[0] for b in both), sum(b[1] for b in both), fit, out, score260.GRIDS["wide"])
        yield fit, out, ready(kern, p, fit, float(np.max([b[2] for b in both])), way)


def targets(p, fit):
    t = S.without(p.base, p.y, fit)
    return t / t[fit].std(0)


def read(O, A, name):
    """One set, read both ways; `checks`: the smallest denominator of the left-out formula, the largest study mean left."""
    import score260

    path = O / f"parts/{name}.npz"
    if path.exists():
        return
    t0, p, tail = time.time(), S.People(O), name.split("_")[2:]
    old, ways = tail == ["old"], ["left out"] if tail == ["old"] else list(WAYS)
    ridge = score260.GRIDS["wide"]["ridge"] if old else WIDE
    y, pred, line, low = np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in ways}, {w: np.zeros(p.y.shape) for w in ways}, {w: np.zeros(2) for w in ways}
    checks = [np.inf, 0.0]
    for fit, out, kern in kernels(p, load(O, A, name), {"T1": (0,), "FLAIR": (1,)}.get(tail[0] if tail else "", (0, 1))):
        t = targets(p, fit)
        y[out] = t[out]
        for w in ways:
            kern.way = w
            pred[w][out], _, first = (score260.kprime_columns if old else two_steps)(kern, t[fit], ridge)
            line[w][out] = 0 if old else kern.line
            low[w] += [np.isclose(first, ridge[0]).mean() / 5, np.isclose(first, ridge[-1]).mean() / 5]
        checks = [float(np.minimum(checks[0], getattr(kern, "low", np.inf))), float(np.maximum(checks[1], kern.left))]  # numpy's, which keep a NaN
    keep = {"checks": np.array(checks if not old else [0.0, 0.0])}
    for w in ways:
        c = WAYS[w]
        keep |= {f"{c}all": 1 - S.share(p, y, pred[w]), f"{c}line": 1 - S.share(p, y, line[w]), f"{c}ends": low[w], **{f"{c}study{k}": 1 - S.share(p, y, pred[w], k) for k in np.unique(p.study)}}
    put(path, **keep)
    print(f"READ {name}: {time.time() - t0:.0f} s", flush=True)


def look(O, names):
    """Lines for the log and what is wrong with the left-out formula, by set."""
    main, lines, bad = S.weights(S.People(O))["both kinds"], [], []
    for n in names:
        with np.load(O / f"parts/{n}.npz") as d:
            a, b, (under, mean) = float(d["all"][0] @ main), float(d["kept_all"][0] @ main), d["checks"]
            lines.append(f"{n}: left out {a:+.4f}, kept apart {b:+.4f}; smallest penalty {d['ends'][0]:.2f}, {d['kept_ends'][0]:.2f}; smallest denominator {under:.1e}; largest study mean left {mean:.1e}")
        bad += [f"ASSERT DENOMINATOR ABOVE 0 fails for {n}: {under:.1e}"] * (not under > 0) + [f"ASSERT STUDY MEANS GONE fails for {n}: {mean:.1e}"] * (not mean < 1e-9)
        bad += [f"the two ways are {abs(a - b):.3f} apart for {n}"] * (not abs(a - b) <= APART)
        bad += [f"exchanged people read {a:+.3f} with the left-out formula"] * (n == "p8_mix" and not MIXED_LOW <= a <= MIXED)
    return lines, bad


def decide(O):
    """Which way of choosing the penalty the verdicts use, fixed before any valid reading was seen: the left-out formula, unless one of its checks fails for any set; then people kept apart, for all sets alike."""
    lines, bad = look(O, SETS)
    main = S.weights(S.People(O))["both kinds"]
    with np.load(O / "parts/p8_mix.npz") as d:
        mix = {w: float(d[f"{c}all"][0] @ main) for w, c in WAYS.items()}
    way = "kept apart" if bad else "left out"
    (O / "way.json").write_text(json.dumps({"way": way, "why": bad, "exchanged people read": mix, "usable": MIXED_LOW <= mix[way] <= MIXED}, indent=1))
    print("\n".join(lines + bad) + f"\nWAY: {way}", flush=True)


def together(O, A, seed):
    """Described: the 8 mm layer of the usual network and the code with small matches; a straight line with a penalty for each part, chosen as the verdicts choose it."""
    path = O / f"parts/together_{seed}.npz"
    if path.exists():
        return
    t0, p, way = time.time(), S.People(O), json.loads((O / "way.json").read_text())["way"]
    parts = [load(O, A, f"p8_c{seed}"), load(O, A, f"code_n{seed}")]
    y, pred, picked = np.zeros(p.y.shape), {k: np.zeros(p.y.shape) for k in ("inside", "code", "both")}, []
    penalties, m = np.array(WIDE) / 1024, len(WIDE)  # both scans' numbers count 1,024 in the reader; here the products are of size 1
    for fit, out in p.folds:
        t, k, own, where = targets(p, fit), [], own_share(p, fit), p.where[fit]
        for x in parts:
            q = sum(product(p, x[v], fit)[0] for v in (0, 1))
            k.append(q / np.diag(q)[fit].mean())
        mean = t[fit].mean(0)
        z, errors, guesses = t[fit] - mean, [], []
        for w in RATIOS:
            q = w * k[0] + (1 - w) * k[1]
            inner = q[np.ix_(fit, fit)]
            lam, u = np.linalg.eigh(inner)
            lam, proj, across, sq = np.maximum(lam, 0), u.T @ z, q[np.ix_(out, fit)] @ u, u**2
            if way == "kept apart":
                errors += list(kept_apart(halves(inner, where), where, z, penalties))
            for a in penalties:
                h = lam / (lam + a)
                if way == "left out":
                    errors.append((((z - u @ (h[:, None] * proj)) / (1 - own - sq @ h)[:, None]) ** 2).sum(0))
                guesses.append(mean + across @ (proj / (lam + a)[:, None]))
        errors, guesses = np.array(errors), np.array(guesses)
        if not np.isfinite(errors).all():
            raise RuntimeError("ASSERT ERRORS FINITE fails, two parts together")
        for key, on in (("inside", slice(-m, None)), ("code", slice(0, m)), ("both", slice(None))):
            best = errors[on].argmin(0)
            pred[key][out] = guesses[on][best, :, np.arange(t.shape[1])].T
            if key == "both":
                picked.append(RATIOS[best // m])
        y[out] = t[out]
    put(path, share=np.mean(picked, 0), **{k: 1 - S.share(p, y, x) for k, x in pred.items()})
    print(f"READ together {seed}: {time.time() - t0:.0f} s", flush=True)


def bias(O, A, name):
    """score425.bias as it is, with these kernels, these numbers and the verdicts' way of choosing the straight line's penalty."""
    import score260

    way = json.loads((O / "way.json").read_text())["way"]
    k_of, l_of, steps = S.kernels, S.load, score260.kprime_columns
    score260.kprime_columns = two_steps  # fold_fits reads it from there; the grid stays stage 425's
    S.kernels, S.load = lambda p, x, parts=None: kernels(p, x, way=way), lambda _, n: load(O, A, n)
    try:
        S.bias(O, name)
    finally:
        S.kernels, S.load, score260.kprime_columns = k_of, l_of, steps


OLDER = {"before": "", "after": "left out", "kept": "kept apart"}


def older(O, A, code):
    """Described: stage 425's codes, each study read by a reader fitted on the other three, and the usual five folds; stage 425's grid; the penalty chosen as stage 425 did, by the corrected formula, and on people kept apart."""
    import score260

    path = O / f"older/{code}.npz"
    if path.exists():
        return
    t0, p, grid = time.time(), S.People(O), score260.GRIDS["wide"]
    x, every, studies = S.load(A / "stage425", code), np.arange(len(p.study)), np.unique(p.study)
    keep, checks = {}, [np.inf, 0.0]
    for name, parts in (("unseen", [(np.flatnonzero(p.study != k), np.flatnonzero(p.study == k)) for k in studies]), ("all", None)):
        y, pred, low = np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in OLDER}, {w: [] for w in OLDER}
        for fit, out, kern in S.kernels(p, x, parts):
            t = S.without(p.base, p.y, fit)
            if parts:
                t = S.without(p.where, t, every)
            t = t / t[fit].std(0)
            y[out] = t[out]
            k_ff = kern.design_train[:, 1:] @ kern.design_train[:, 1:].T
            size = np.maximum(p.where[fit].sum(0), 1)
            left = float(np.abs(p.where[fit].T @ k_ff @ p.where[fit] / size / size[:, None]).max() ** 0.5 / np.sqrt(np.trace(k_ff) / len(fit)))
            ready(kern, p, fit, left)
            for w, kern.way in OLDER.items():
                pred[w][out], _, first = (score260.kprime_columns if w == "before" else two_steps)(kern, t[fit], grid["ridge"])
                low[w].append(np.isclose(first, grid["ridge"][0]).mean())
            checks = [float(np.minimum(checks[0], kern.low)), float(np.maximum(checks[1], left))]  # numpy's, which keep a NaN
        for w in OLDER:
            if parts:
                keep |= {f"unseen{k}_{w}": 1 - S.share(p, y, pred[w], k) for k in studies} | {f"unseen{k}_{w}_low": low[w][i] for i, k in enumerate(studies)}
            else:
                keep |= {f"all_{w}": 1 - S.share(p, y, pred[w]), f"all_{w}_low": np.mean(low[w])}
    put(path, checks=np.array(checks), **keep)
    print(f"OLDER {code}: {time.time() - t0:.0f} s", flush=True)


def older_result(O, A):
    p = S.People(O)
    main, d = S.weights(p)["both kinds"], {c: np.load(O / f"older/{c}.npz") for c in S.CODES}
    first = {c: np.load(A / f"stage425/parts/{c}.npz") for c in S.CODES}
    keys = [f"unseen{k}" for k in np.unique(p.study)] + ["all"]
    far = float(np.max([np.abs(d[c][f"{k}_before"] - first[c][k]).max() for c in S.CODES for k in keys]))
    of = lambda kind, key: np.stack([d[f"{kind}{s}"][key] @ main for s in SEEDS])
    name = lambda k: "five folds" if k == "all" else f"{S.STUDIES[int(k[6:])]} left out, {int((p.study != int(k[6:])).sum())} people fit"
    apart = float(np.max([np.abs(of(x, f"{k}_after")[:, 0] - of(x, f"{k}_kept")[:, 0]).max() for x in S.KINDS for k in keys]))
    under, left = float(np.min([x["checks"][0] for x in d.values()])), float(np.max([x["checks"][1] for x in d.values()]))
    out = {"largest distance to stage 425": far, "largest distance between the two ways": apart, "smallest denominator": under, "largest study mean left": left, "reads": {}, "leads": {}, "smallest penalty": {}}
    for k in keys:
        for w in OLDER:
            out["reads"] |= {f"{name(k)}; {S.KINDS[x]}; {w}": S.ends(of(x, f"{k}_{w}")) + [of(x, f"{k}_{w}")[:, 0].tolist()] for x in S.KINDS}
            out["leads"] |= {f"{name(k)}; n minus {x}; {w}": S.ends(of("n", f"{k}_{w}") - of(x, f"{k}_{w}")) + [(of("n", f"{k}_{w}") - of(x, f"{k}_{w}"))[:, 0].tolist()] for x in "acr"}
            out["smallest penalty"] |= {f"{name(k)}; {S.KINDS[x]}; {w}": float(np.mean([d[f"{x}{s}"][f"{k}_{w}_low"] for s in SEEDS])) for x in S.KINDS}
    out["five folds, corrected minus first"] = move = {S.KINDS[x]: float((of(x, "all_after") - of(x, "all_before"))[:, 0].mean()) for x in S.KINDS}
    good = under > 0 and left < 1e-7 and apart <= APART and far <= KEEP
    lines = [f"stage 425 again; {'USE after' if under > 0 and left < 1e-7 and apart <= APART else 'THE LEFT-OUT FORMULA FAILED A CHECK: USE kept'}; saved readings come back within {far:.1e}{'' if far <= KEEP else ' C5 FAILS'}; the two ways at most {apart:.4f} apart; smallest denominator {under:.1e}; largest study mean left {left:.1e}"]
    lines += [f"{a}, {k}: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]; copies " + " ".join(f"{q:+.4f}" for q in x[3]) for a in ("reads", "leads") for k, x in out[a].items()] + [f"smallest penalty, {k}: {x:.3f}" for k, x in out["smallest penalty"].items()]
    lines += [f"five folds, {k}, corrected minus first: {x:+.4f}" + (" MOVES BY MORE THAN .003" if abs(x) > .003 else "") for k, x in move.items()]
    (O / "older.json").write_text(json.dumps(out, indent=1))
    (O / "older.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\nOLDER {'DONE' if good else 'DONE, LOOK AT THE FIRST LINE'}", flush=True)


def result(O, A):
    p, ends = S.People(O), S.ends
    g = S.weights(p)
    main = g["both kinds"]
    say = json.loads((O / "way.json").read_text())
    pre = WAYS[say["way"]]
    parts = {n: {k.removeprefix(pre) if pre else k: x for k, x in np.load(O / f"parts/{n}.npz").items() if k.startswith(pre) and (pre or not k.startswith("kept_"))} for n in SETS} | {n: dict(np.load(O / f"parts/{n}.npz")) for n in GATE}
    both = {s: np.load(O / f"parts/together_{s}.npz") for s in SEEDS}
    for x in (*parts.values(), *both.values()):
        if not all(np.isfinite(v).all() for v in x.values()):
            raise SystemExit("C3 FAILS: not finite")
    r = lambda form, kind, w=main, key="all", tail="": np.stack([parts[f"{form}_{kind}{s}{tail}"][key] @ w for s in SEEDS])
    lead = {f: r(f, "c") - r(f, "a") for f in FORMS}
    gaps = {"inside, contrastive minus autoencoder": lead["p8"], "inside, contrastive minus untrained": r("p8", "c") - r("p8", "u"), "codes, contrastive minus autoencoder": lead["code"], "lead inside minus lead of the codes": lead["p8"] - lead["code"]}
    v, pair = {k: ends(x) for k, x in gaps.items()}, {k: x[:, 0].tolist() for k, x in gaps.items()}
    ok = lambda k: v[k][0] >= LEAD and v[k][1] > 0 and min(pair[k]) > 0
    one, two, _, four = gaps
    rule1 = ok(one) and ok(two)
    rule2 = rule1 and v[four][0] > 0 and v[four][1] > 0
    mix = float(parts["p8_mix"]["all"][0] @ main)
    gain = lambda form, kind: r(form, kind) - (r(form, kind, tail="_T1") + r(form, kind, tail="_FLAIR")) / 2
    lost = lambda t: r("p8", "c", tail=t) - r("code", "c", tail=t)
    second = {"rule a, codes (described: seen before): gain of the autoencoder minus gain of contrastive": gain("code", "a") - gain("code", "c"), "rule a, contrastive: gain inside minus gain of the code": gain("p8", "c") - gain("code", "c"), "rule b, contrastive, inside minus code: T1 alone minus FLAIR alone": lost("_T1") - lost("_FLAIR")}
    v2, pair2 = {k: ends(x) for k, x in second.items()}, {k: x[:, 0].tolist() for k, x in second.items()}
    each = [v2[k][0] >= SECOND and min(pair2[k]) >= SECOND for k in second]
    yes = lambda on, no="NOT CONFIRMED": "CAN'T TELL (exchanged people do not read about 0 either way)" if not say["usable"] else "HOLDS" if on else no
    word = {"rule 1, THE NETWORKS LEAD IN NEW PEOPLE": yes(rule1), "rule 2, THE CODE HIDES IT": yes(rule2)}
    word2 = {"rule a, THE SECOND SCAN ADDS NOTHING TO THE CONTRASTIVE CODE": yes(each[0] and each[1], "FAILS") + f" (codes {'yes' if each[0] else 'no'}, described; inside {'yes' if each[1] else 'no'})", "rule b, WHAT THE CODE LEAVES OUT COMES MOSTLY FROM T1": yes(each[2], "FAILS")}
    f3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    names = {"both kinds": main, **{k: g[k] for k in S.GROUPS}, **{k: w for k, w in g.items() if k not in ("both kinds", *S.GROUPS)}}
    out = {"people": len(p.study), "measures": len(p.names), "answers": word, "two more rules": word2, "gaps": v, "pairs": pair, "gaps of the two more rules": v2, "pairs of the two more rules": pair2, "penalty chosen": say, "exchanged people read": mix, "largest distance to stage 425's readings": json.loads((O / "gate.json").read_text())["far"]}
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
    out["penalty at an end of its grid, smallest and largest"] = {f"{FORMS[f]}; {KINDS[k]}": np.mean([parts[f"{f}_{k}{s}"]["ends"] for s in SEEDS], 0).round(4).tolist() for f in FORMS for k in KINDS}
    out["codes with stage 425's grid"] = {KINDS[k]: float(r("code", k, tail="_old")[:, 0].mean()) for k in "ca"}
    lines = [f"{k}: {x}" for k, x in word.items()] + [f"{k}: {f3(v[k])}; pairs " + " ".join(f"{q:+.4f}" for q in pair[k]) for k in v] + [f"people {out['people']}, volumes {out['measures']}; exchanged people read {mix:.4f}; stage 425's readings come back within {out['largest distance to stage 425' + chr(39) + 's readings']:.1e}"]
    how = "left-out formula" if say["way"] == "left out" else "THE LEFT-OUT FORMULA FAILED A CHECK, ALL VERDICTS READ WITH PENALTIES CHOSEN ON PEOPLE KEPT APART: " + "; ".join(say["why"])
    lines = [f"penalties: {how}"] + lines + [f"{k}: {x}" for k, x in word2.items()] + [f"{k}: {f3(v2[k])}; pairs " + " ".join(f"{q:+.4f}" for q in pair2[k]) for k in second]
    lines += [f"gain from the second scan, {FORMS[f]}, {KINDS[k]}: {f3(ends(gain(f, k)))}; copies " + " ".join(f"{q:+.4f}" for q in gain(f, k)[:, 0]) for f in ("p8", "code") for k in KINDS]
    for part in ("readings", "leads", "by study", "together"):
        lines += [f"{part}, {k}: " + (f3(x) if isinstance(x, list) else f"{x:.4f}") for k, x in out[part].items()]
    lines += [f"penalty at the smallest, largest of its grid, {k}: {x[0]:.3f}, {x[1]:.3f}" for k, x in out["penalty at an end of its grid, smallest and largest"].items()] + [f"codes with stage 425's grid, {k}: {x:.4f}" for k, x in out["codes with stage 425's grid"].items()]
    head = ["GIF volume", "kind"] + [f"{'inside' if f == 'p8' else 'code'} {KINDS[k]}" for f in ("p8", "code") for k in KINDS]
    cols = [np.mean([parts[f"{f}_{k}{s}"]["all"][0] for s in SEEDS], 0) for f in ("p8", "code") for k in KINDS]
    with open(O / "measures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([n, k, *(f"{c[i]:.4f}" for c in cols)] for i, (n, k) in enumerate(zip(p.names, p.kind)))
    put(O / "draws.npz", **{f"{f}_{k}": r(f, k) for f in FORMS for k in KINDS}, **{f"{f}_{k}_{t}": r(f, k, tail=f"_{t}") for f in ("p8", "code") for k in KINDS for t in ("T1", "FLAIR")})  # means over the volumes; no person
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)
    return out


def bias_result(O, A):
    p = S.People(O)
    main, way = S.weights(p)["both kinds"], json.loads((O / "way.json").read_text())["way"]
    left = {n: np.load(O / f"bias/{n}.npz") for n in BIASED} | {f"code_{k}{s}": np.load(A / f"stage425/bias/{k}{s}.npz") for k in "ca" for s in SEEDS}
    if not all(np.isfinite(x[k]).all() for x in left.values() for k in x.files):
        raise SystemExit("C3 FAILS: not finite")
    if max(np.abs(x["nothing"] - left["code_c42"]["nothing"]).max() for x in left.values()) > 1e-9:
        raise SystemExit("C3 FAILS: the sets met other made-up studies")
    b = lambda form, kind, how: np.stack([left[f"{form}_{kind}{s}"][how] @ main for s in SEEDS])
    sets, hows = [("p8", k) for k in KINDS] + [("code", k) for k in "ca"], ("gentler", "usual")
    out = {"penalty chosen inside": way, "bias": {f"{FORMS[f]}; {KINDS[k]}; {how}": S.ends(b(f, k, how)) + [b(f, k, how)[:, 0].tolist()] for f, k in sets for how in hows}, "nothing adjusted": float(left["code_c42"]["nothing"][0] @ main)}
    out["less bias"] = {f"{FORMS[f]}; contrastive against {KINDS[k]}; {how}": S.ends(b(f, k, how) - b(f, "c", how)) + [(b(f, k, how) - b(f, "c", how))[:, 0].tolist()] for f, k in (("p8", "a"), ("p8", "u"), ("code", "a")) for how in hows}
    lines = [f"penalty chosen inside: {way}; nothing adjusted {out['nothing adjusted']:.4f}"] + [f"{part}, {k}: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]; copies " + " ".join(f"{q:+.4f}" for q in x[3]) for part in ("bias", "less bias") for k, x in out[part].items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS DONE", flush=True)


def main():
    import score431 as me  # so that workers load these functions by name
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("read", "result", "bias", "biasresult", "older"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    O, A = a.o, a.adni
    if a.cmd == "result":
        return me.result(O, A)
    if a.cmd == "biasresult":
        return me.bias_result(O, A)
    if a.cmd == "bias":
        Parallel(n_jobs=a.jobs)(delayed(me.bias)(O, A, n) for n in BIASED)
        return
    link = O / "people.npz"
    if not link.exists():
        link.symlink_to((A / "stage425/people.npz").resolve())
    if a.cmd == "older":
        Parallel(n_jobs=a.jobs)(delayed(me.older)(O, A, c) for c in S.CODES)
        return me.older_result(O, A)
    Parallel(n_jobs=a.jobs)(delayed(me.read)(O, A, n) for n in GATE)
    far = float(np.max([np.abs(np.load(O / f"parts/{n}.npz")["all"] - np.load(A / f"stage425/parts/{n.split('_')[1]}.npz")["all"]).max() for n in GATE]))
    (O / "gate.json").write_text(json.dumps({"far": far}))
    if not far <= KEEP:
        raise SystemExit(f"C1 FAILS: stage 425's readings come back only within {far:.1e}")
    print(f"C1 passes: {far:.1e}", flush=True)
    Parallel(n_jobs=min(a.jobs, len(FIRST)))(delayed(me.read)(O, A, n) for n in FIRST)
    lines, bad = me.look(O, FIRST)
    print("\n".join(["FIRST LOOK"] + lines + bad), flush=True)
    Parallel(n_jobs=a.jobs)(delayed(me.read)(O, A, n) for n in SETS)
    me.decide(O)
    Parallel(n_jobs=a.jobs)(delayed(me.together)(O, A, s) for s in SEEDS)
    print("READ DONE", flush=True)


if __name__ == "__main__":
    main()
