"""Stage 456 (rules: RULES.md): with few people, does a brain node from contrastive's code find a made-up marker's link with the brain more often than one from the autoencoder's, each model at its own best number of patterns? Saved codes, processor only.

  python fair456.py nodes|again|choose|known|parts|real|result O --adni A [--jobs J]

The brain node is the first k main patterns of all 512 numbers of a scan (training people only). One F test beside age, its square and sex says whether a marker is linked with it, so the level is the rate of false links for every model and every k.
O/local keeps one row a person and stays on the cluster; the json files hold group numbers only.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import brain434 as B
import engine446 as E
import numpy as np
import parcels446 as P
import shared452 as S
from scipy.stats import f as F_dist

N_TRAIN = int(os.environ.get("S434_ANY", 0)) or B.N_TRAIN
CHOOSE, ROUNDS, PARTS, REPEATS = (int(v) for v in os.environ.get("S456_SIZES", "200,400,40,100").split(","))
SIX, THREE = (42, 1, 2, 3, 4, 5), (42, 1, 2)
KINDS = {  # letter: (arm, model, seeds, file)
    "C": ("regions", "contrastive", THREE, "stage330/joined/F16_s{}.npz"), "A": ("regions", "autoencoder", (42,), "stage352/joined/Ap_s{}.npz"), "U": ("regions", "untrained", THREE, "stage330/joined/U16_s{}.npz"),
    "c": ("whole brain", "contrastive", SIX, "stage406/c{}.npz"), "a": ("whole brain", "autoencoder", SIX, "stage406/a{}.npz"), "u": ("whole brain", "untrained", SIX, "stage406/u{}.npz"),
    "n": ("tuned, 2 mm", "contrastive", THREE, "stage437/n{}.npz"), "t": ("tuned, 2 mm", "autoencoder", THREE, "stage437/t{}.npz"), "v": ("tuned, 2 mm", "untrained", THREE, "stage437/u{}.npz")}
NETS = [f"{k}{s}" for k in KINDS for s in KINDS[k][2]]
KS, LEVEL, SHARES, LINE = (1, 2, 3, 5, 10, 20, 30, 60), .03, (.16, .30), .10
VIEWS = ("T1", "FLAIR", "average", "side by side")
WHO = {"177": ("unseen", None), "100": ("unseen", 100), "613": ("everyone", None)}
WHOLE_HALF = {"total grey matter": 0, "grey and white matter": 0, "both lateral ventricles": 1, "mean thickness": 1}
PART_W, PART_LEVELS = (2, 5, 10), (.05, .03, .02, .01)
PART_NETS = {"C42": "contrastive_42", "C1": "contrastive_1", "C2": "contrastive_2", "A42": "autoencoder_42"}
NOISE = 40
D = P.D


def call(job):
    return globals()[job[0]](*job[1:])


def go(jobs, n):
    return P.go_with(call, jobs, n)


# --- the brain nodes --------------------------------------------------------------------------------------------------------------


def numbers(A, net):
    """(2 scans, everybody in the order of stage 384's list, 512). People are looked up by their ID in each file."""
    who, path = np.load(A / "stage384/ids.npy").astype(str), A / KINDS[net[0]][3].format(net[1:])
    with np.load(path) as d:
        if net[0] in "CAU":
            x, ids = (np.concatenate([d[f"{w}_{t}"] for t in ("train", "val", "test")], ax) for w, ax in (("code", 1), ("ids", 0)))
        else:
            x, ids = d["code"], np.load(path.with_name("ids.npy"))
    at = {p: i for i, p in enumerate(ids.astype(str))}
    if len(at) != len(ids) or set(at) != set(who) or x.shape != (2, len(who), 512) or not np.isfinite(x).all():
        raise SystemExit(f"{net}: other people, another size, or not finite")
    if net[0] in "CAU" and {at[p] for p in who[:N_TRAIN]} != set(range(N_TRAIN)):
        raise SystemExit(f"{net}: other training people")
    return x[:, [at[p] for p in who]].astype(np.float64)


def patterns(x, rows):
    """{T1, FLAIR: the main patterns, largest first; average|k: the two scans' k patterns paired, and their mean}, for the cohort's people."""
    fit = np.arange(N_TRAIN)
    one = [P.main_patterns(P.scaled(v, fit), fit, max(KS)) for v in x]
    out = {"T1": one[0][rows], "FLAIR": one[1][rows]}
    for k in KS:
        out[f"average|{k}"] = sum(P.paired(one[0][:, :k], one[1][:, :k], fit, k))[rows]
    return out


def node_one(a, net):
    got = patterns(numbers(a.adni, net), D.d.rows)
    B.put(a.o / f"local/{net}.npz", **got)
    r = {"agreement of T1 and FLAIR, pairs of the first 2, 10, 60 patterns, unseen people": {}}
    new = D.d.held
    for k in (2, 10, 60):
        q = [B.span(np.column_stack([np.ones(new.sum()), got[v][new][:, :k]]))[:, 1:] for v in ("T1", "FLAIR")]
        r["agreement of T1 and FLAIR, pairs of the first 2, 10, 60 patterns, unseen people"][k] = P.fine((np.linalg.svd(q[0].T @ q[1])[1] ** 2).mean())
    return net, r


def nodes(a):
    if np.isin(D.d.rows[D.d.held], np.arange(N_TRAIN)).any():
        raise SystemExit("an unseen person was trained on")
    B.write(a.o / "nodes.json", dict(go([("node_one", a, n) for n in NETS], a.jobs)))
    print("NODES", len(NETS), flush=True)


def region(name):
    """A measure's region without its side and kind."""
    return re.sub("^(Left|Right)", "", name.split(" ")[0])


def halves():
    """Which half each cause belongs to: the known-place measures by region (every other one of the sorted regions, both sides and all kinds together, all ventricles with the whole-brain ventricle measure), then the four whole-brain measures."""
    regions = sorted({region(m) for m in D.measures if "Ventricle" not in m})
    half = {r: i % 2 for i, r in enumerate(regions)}
    return np.array([half.get(region(m), 1) for m in D.measures] + [WHOLE_HALF[w] for w in D.whole])


def ready(a):
    S.ready(argparse.Namespace(o=a.adni / "stage452", adni=a.adni, jobs=a.jobs))
    D.half = halves()
    D.kind = np.array([0] * len(D.measures) + [1] * len(D.whole))  # one place, whole brain
    D.nodes = {n: B.take(a.o / f"local/{n}.npz") for n in NETS if (a.o / f"local/{n}.npz").exists()}
    for f in ("choice", "part_choice"):
        if (a.o / f"{f}.json").exists():
            setattr(D, f, json.loads((a.o / f"{f}.json").read_text())["chosen"])


# --- made-up markers and the test --------------------------------------------------------------------------------------------------


def causes(use):
    """Every cause for the people `use`, free of age and sex, size one."""
    y = [B.drivers(D.d, use, D.column[: len(D.measures)])] + [B.drivers(D.d, use, v).sum(1) for v in D.whole.values()]
    return E.clean(np.column_stack(y), beside(use))[0] * np.sqrt(len(use))


def beside(use):
    return np.column_stack([P.base_of(use), *P.age_sex(use)])


def people(size, i, key):
    who, n = WHO[size]
    r = np.random.default_rng([456, key, list(WHO).index(size), i])
    return np.sort(r.permutation(D.known[who])[: n or D.size[who]]), r


def markers(use, r):
    """Columns: strength x half of the noise x cause, then markers without a cause."""
    y = causes(use)
    return np.column_stack([*(np.sqrt(h) * y + np.sqrt(1 - h) * P.noise(r, use, y.shape[1]) for h in SHARES for _ in (0, 1)), P.noise(r, use, NOISE)])


def linked(node, base, made, ks, step=1):
    """For each k in ks: is each marker linked with the first k * step columns of the node, beside base? One F test at LEVEL."""
    q0 = B.span(base)
    x = node - q0 @ (q0.T @ node)
    q = np.linalg.qr(x / np.linalg.norm(x, axis=0))[0]
    y = made - q0 @ (q0.T @ made)
    got, total = np.cumsum((q.T @ y) ** 2, 0), (y**2).sum(0)
    out = []
    for k in ks:
        w, left = k * step, len(y) - q0.shape[1] - k * step
        out.append(got[w - 1] / w / ((total - got[w - 1]) / left) > F_dist.isf(LEVEL, w, left))
    return np.array(out)


def looks(net, use, base, made):
    """views x numbers of patterns x markers."""
    d = D.nodes[net]
    both = np.stack([d["T1"][use], d["FLAIR"][use]], 2).reshape(len(use), -1)  # T1's first, FLAIR's first, T1's second, ...
    room = [k for k in KS if 2 * k < len(use) - base.shape[1] - 10]
    side = linked(both[:, : 2 * max(room)], base, made, room, 2)
    side = np.concatenate([side, np.zeros((len(KS) - len(room), made.shape[1]), bool)])  # too few people for that many numbers: never linked, so never chosen
    return np.array([linked(d["T1"][use], base, made, KS), linked(d["FLAIR"][use], base, made, KS), np.concatenate([linked(d[f"average|{k}"][use], base, made, (k,)) for k in KS]), side])


def round_one(size, i, key):
    """{net: (views x ks x strengths x halves of the noise x causes, views x ks false links)}; the same people and noise for every net."""
    use, r = people(size, i, key)
    made, base, c, out = markers(use, r), beside(use), len(D.half), {}
    for net in D.nodes:
        x = looks(net, use, base, made)
        out[net] = np.packbits(x[..., :-NOISE].reshape(len(VIEWS), len(KS), len(SHARES), 2, c)), x[..., -NOISE:].mean(-1)
    x = looks("c42", use[r.permutation(len(use))], base, made)  # another person's code
    return out, x[..., : 2 * c].mean(-1)


def rounds(size, key, n, jobs):
    """{net: rounds x views x ks x strengths x halves of the noise x causes}, {net: views x ks: false links}, other people's codes: views x ks."""
    c = len(D.half)
    shape = (len(VIEWS), len(KS), len(SHARES), 2, c)
    got = go([("round_one", size, i, key) for i in range(n)], jobs)
    return ({m: np.array([np.unpackbits(g[m][0], count=int(np.prod(shape))).reshape(shape) for g, _ in got]) for m in NETS},
            {m: np.mean([g[m][1] for g, _ in got], 0) for m in NETS}, np.mean([o for _, o in got], 0))


def kinds(x, half):
    """The last axis is causes: mean of the one-place and of the whole-brain causes of this half (or of both)."""
    on = np.ones(len(D.half), bool) if half is None else D.half == half
    return np.stack([x[..., on & (D.kind == k)].mean(-1) for k in (0, 1)], -1)


def nets_of(arm, model):
    return [f"{k}{s}" for k, (a, m, seeds, _) in KINDS.items() if (a, m) == (arm, model) for s in seeds]


ARMS = {arm: [m for a, m, *_ in KINDS.values() if a == arm] for arm in dict.fromkeys(v[0] for v in KINDS.values())}


def best_of(score):
    """The fewest patterns within .01 of the most links found."""
    return int(np.flatnonzero(score >= score.max() - .01)[0])


def choose(a):
    """For each model apart: the number of patterns for T1, for FLAIR, and for both scans together with the better way to join them. Own draws of people; on one half of the causes (used to judge the other), and on all (used for the real graphs)."""
    chosen, tables = {}, {}
    for size in WHO:
        x = rounds(size, 7, CHOOSE, a.jobs)[0]
        for arm, models in ARMS.items():
            for m in models:
                z = np.mean([x[n][:, :, :, 0].mean((0, 3)) for n in nets_of(arm, m)], 0)  # views x ks x causes
                r = chosen.setdefault(size, {}).setdefault(arm, {})[m] = {}
                for name, half in (("half 0", 0), ("half 1", 1), ("all", None)):
                    s = kinds(z, half).mean(-1)
                    r[name] = {"T1": KS[best_of(s[0])], "FLAIR": KS[best_of(s[1])]}
                    way = 2 if s[2].max() >= s[3].max() else 3
                    r[name]["both"] = [VIEWS[way], KS[best_of(s[way])]]
                tables[f"{size}|{arm}|{m}"] = {v: {k: P.fine(kinds(z, None)[i, j].tolist()) for j, k in enumerate(KS)} for i, v in enumerate(VIEWS)}
    B.write(a.o / "choice.json", {"chosen": chosen, "links found on the choosing draws, one place and whole brain": tables})
    print("CHOICE", json.dumps({q: v["all"] for q, v in ((f"{arm}|{m}", chosen["177"][arm][m]) for arm in ARMS for m in ARMS[arm])}), flush=True)


def judged(x, c, strength=0):
    """rounds x halves of the noise x kinds, for one scan and for both: each half of the causes with the setting chosen on the other."""
    out = {"one scan": [], "both scans": []}
    for half in (0, 1):
        s = c[f"half {1 - half}"]
        at = lambda view, k: kinds(x[:, VIEWS.index(view), KS.index(k), strength], half)  # noqa: E731
        out["one scan"].append((at("T1", s["T1"]) + at("FLAIR", s["FLAIR"])) / 2)
        out["both scans"].append(at(*s["both"]))
    return {v: np.mean(q, 0) for v, q in out.items()}


def gap(g, factor, lone):
    """g: rounds x copies x halves of the noise x kinds. lone: the other model has one copy only, whose luck is as large as a copy's of this model."""
    r = B.gap_known(g.mean(-1), factor)
    se = (r["high"] - r["low"]) / 3.92
    if lone:
        se = np.hypot(se, g.mean((0, 2, 3)).std(ddof=1))
    m = r["gap"]
    return {"gap": P.fine(m), "low": P.fine(m - 1.96 * se), "high": P.fine(m + 1.96 * se), "one place": P.fine(g[..., 0].mean()), "whole brain": P.fine(g[..., 1].mean()), "copies": P.fine(g.mean((0, 2, 3)).tolist())}


def holds(r, sign=1):
    lo = r["low"] if sign > 0 else -r["high"]
    return bool(sign * r["gap"] >= LINE and lo > 0 and sign * r["one place"] > 0 and sign * r["whole brain"] > 0 and (len(r["copies"]) < 6 or sum(sign * v > 0 for v in r["copies"]) >= 5))


def word(regions, whole):
    for sign, who in ((1, "CONTRASTIVE"), (-1, "AUTOENCODER")):
        a, b = holds(regions, sign), holds(whole, sign)
        if a or b:
            return f"{who} FINDS MORE" if a and b else f"{who} FINDS MORE, ONLY IN THE REGION NETWORKS" if a else f"{who} FINDS MORE, ONLY IN THE WHOLE-BRAIN NETWORKS"
    return "NOT SHOWN"


def known(a):
    out = {"people": {}, "rounds": ROUNDS, "causes: one place, whole brain, by half": [[int(((D.half == h) & (D.kind == k)).sum()) for k in (0, 1)] for h in (0, 1)], "found": {}, "gaps": {}, "found by number of patterns": {}, "false links": {}, "words": {}}
    for size, (who, n) in WHO.items():
        x, false, other = rounds(size, 1, ROUNDS, a.jobs)
        n, pool = n or D.size[who], len(D.known[who])
        out["people"][size] = [n, pool]
        factor = np.sqrt(n / (pool - n))
        on = other > 0  # not the settings with too many numbers for the people
        out["false links"][size] = {"smallest, largest": P.fine([min(v[on].min() for v in false.values()), max(v[on].max() for v in false.values())]), "mean by model": {f"{arm}|{m}": P.fine(np.mean([false[q][:3] for q in nets_of(arm, m)])) for arm in ARMS for m in ARMS[arm]},
                                    "other people's codes, by way to use the scans": P.fine([v[t].mean() for v, t in zip(other, on)])}
        for arm, models in ARMS.items():
            for h, share in enumerate(SHARES):
                z = {m: [judged(x[q], D.choice[size][arm][m], h) for q in nets_of(arm, m)] for m in models}
                for view in ("one scan", "both scans"):
                    g = {m: np.stack([q[view] for q in v], 1) for m, v in z.items()}  # rounds x copies x halves of the noise x kinds
                    out["found"][f"{size}|{arm}|{view}|{share}"] = {m: dict(zip(("one place", "whole brain", "together"), P.fine([*v.mean((0, 1, 2)), v.mean()]))) for m, v in g.items()}
                    r = out["gaps"][f"{size}|{arm}|{view}|{share}"] = {}
                    for one, two in (("contrastive", "autoencoder"), ("contrastive", "untrained"), ("autoencoder", "untrained")):
                        r[f"{one} - {two}"] = gap(g[one] - g[two], factor, g[one].shape[1] != g[two].shape[1])
            for m in models:
                out["found by number of patterns"][f"{size}|{arm}|{m}"] = {v: {k: P.fine(kinds(np.mean([x[q][:, i, j, 0] for q in nets_of(arm, m)], (0, 1, 2)), None).tolist()) for j, k in enumerate(KS)} for i, v in enumerate(VIEWS)}
        for view in ("one scan", "both scans"):
            out["words"][f"{size}|{view}"] = word(*(out["gaps"][f"{size}|{arm}|{view}|{SHARES[0]}"]["contrastive - autoencoder"] for arm in ("regions", "whole brain")))
    B.write(a.o / "known.json", out)
    print("KNOWN", json.dumps(out["words"]), flush=True)


# --- stage 452's own graph, each model at its own setting (described) ----------------------------------------------------------------


def part_one(net, view, w, i, key):
    """One shared node and 16 own parts, as in stage 452: is any of the 17 linked? Levels x causes (20 of one place, then the whole-brain ones), and false links by level."""
    use, r = people("177", i, key)
    y = causes(use)
    pick = np.r_[np.sort(r.permutation(len(D.measures))[:20]), len(D.measures) + np.arange(len(D.whole))]
    made = np.column_stack([np.sqrt(SHARES[0]) * y[:, pick] + np.sqrt(1 - SHARES[0]) * P.noise(r, use, len(pick)), P.noise(r, use, 20)])
    got = S.by_pc(PART_NETS[net], view, use, P.base_of(use), P.age_sex(use), made, "shared", PART_LEVELS, w, 3)[0]
    x = np.array([got[q].any(1) for q in PART_LEVELS])
    return pick, x[:, : len(pick)], x[:, len(pick) :].mean(1)


def parts(a):
    X, false = {}, {}
    for key, n in ((7, PARTS // 2), (1, PARTS)):
        jobs = [("part_one", m, v, w, i, key) for m in PART_NETS for v in ("T1", "FLAIR") for w in PART_W for i in range(n)]
        for (_, m, v, w, i, _), (pick, x, none) in zip(jobs, go(jobs, a.jobs)):
            z = np.full((len(PART_LEVELS), len(D.half)), np.nan)
            z[:, pick] = x
            X.setdefault((key, m, w), []).append(z)
            false.setdefault((key, m, w), []).append(none)
    score = lambda key, nets, w, half: np.mean([[np.nanmean(np.array(X[key, m, w])[:, :, (D.kind == k) & (D.half == half)], (0, 2)) for k in (0, 1)] for m in nets], (0, 1))  # noqa: E731
    chosen, found = {}, {}
    for model, nets in (("contrastive", ["C42", "C1", "C2"]), ("autoencoder", ["A42"])):
        fair = {(w, j): np.mean([false[7, m, w] for m in nets], (0, 1))[j] for w in PART_W for j in range(len(PART_LEVELS))}
        got = []
        for half in (0, 1):
            on = {q: score(7, nets, q[0], 1 - half)[q[1]] for q, v in fair.items() if v <= LEVEL}
            w, j = max(on, key=on.get) if on else (min(PART_W), len(PART_LEVELS) - 1)
            got.append([score(1, [m], w, half)[j] for m in nets])
            chosen.setdefault(model, []).append({"shared patterns": w, "level": PART_LEVELS[j], "false links when judged": P.fine(np.mean([false[1, m, w] for m in nets], (0, 1))[j])})
        found[model] = {"found": P.fine(np.mean(got)), "copies": P.fine(np.mean(got, 0).tolist())}
    grid = {f"{m}|{w}": {str(q): P.fine([np.mean([score(1, [m], w, h)[j] for h in (0, 1)]), np.mean(false[1, m, w], 0)[j]]) for j, q in enumerate(PART_LEVELS)} for m in PART_NETS for w in PART_W}
    B.write(a.o / "parts.json", {"what": "described only; any of stage 452's 17 brain nodes linked, 177 people, one scan, .16", "chosen (on the other half of the causes)": chosen, "found at the own setting": found, "every setting: found, false links": grid})
    print("PARTS", json.dumps(found), json.dumps(chosen), flush=True)


# --- the real graphs (described) ---------------------------------------------------------------------------------------------------------


def real_one(net, graph, size):
    """One brain node beside age, sex, APOE4, the markers and cognition (PC at LEVEL): links of the brain node in everybody and in repeats with 80% of the people, by view."""
    use, more, base, _ = P.setting(graph)
    arm, model = KINDS[net[0]][:2]
    c, d, n, out = D.choice[size][arm][model]["all"], D.nodes[net], len(use), {}
    for view in ("T1", "FLAIR", "both"):
        way, k = c["both"] if view == "both" else (view, c[view])
        node = d[f"average|{k}"][use] if way == "average" else np.column_stack([d["T1"][use, :k], d["FLAIR"][use, :k]]) if way == "side by side" else d[way][use, :k]
        fit = lambda s: E.pc(P.graph_of([node[s]], [x[s] for x in more], base[s], S.DEEP), roots=(1, 2, 3), sink=len(more), alpha=LEVEL)[0][-1][0, 1:]  # noqa: E731
        out[view] = np.array([fit(np.arange(n)), *(fit(np.sort(np.random.default_rng([456, 3, i]).permutation(n)[: round(B.PART * n)])) for i in range(REPEATS))]).astype(float)
    return out


def real(a):
    out = {}
    for graph, size in (("unseen", "177"), ("everyone", "613"), ("unseen, site and settings", "177")):
        use, _, _, names = P.setting(graph)
        got = dict(zip(NETS, go([("real_one", n, graph, size) for n in NETS], a.jobs)))
        out[graph] = {"people": len(use), "nodes": names, "share of repeats, %, by copy": {f"{KINDS[n[0]][0]}|{KINDS[n[0]][1]}|{n}": {v: np.round(100 * x[1:].mean(0)).astype(int).tolist() for v, x in got[n].items()} for n in NETS}}
    B.write(a.o / "real.json", out)
    print("REAL", len(out), flush=True)


# --- a second look, and the end ------------------------------------------------------------------------------------------------------------


def again(a):
    """The nodes from the covariance's own vectors and stage 452's saved shared patterns; the test by ordinary regressions."""
    who, fit, far = np.load(a.adni / "stage384/ids.npy").astype(str), np.arange(N_TRAIN), []
    same = lambda u, v: float(np.linalg.svd(B.span(u - u.mean(0)).T @ B.span(v - v.mean(0)))[1].min())  # noqa: E731
    spaces = []
    for net in ("C42", "A42", "c42", "a1"):
        x = numbers(a.adni, net)
        for v, view in zip(x, ("T1", "FLAIR")):
            z = (v - v[fit].mean(0)) / v[fit].std(0)
            vec = np.linalg.eigh(np.cov(z[fit].T))[1][:, ::-1]
            spaces += [same((z @ vec[:, :k])[D.d.rows], D.nodes[net][view][:, :k]) for k in (2, 10, 60)]
    for net, old in PART_NETS.items():
        spaces += [same(D.own[old][f"W|{w}"][i], D.nodes[net][view][:, :w]) for w in (2, 5, 10) for i, view in enumerate(("T1", "FLAIR"))]
    differ = total = 0
    for i, net in enumerate(("C42", "A42", "c1", "a1", "n2", "t42")):
        use, r = people("177", i, 5)
        made, base = markers(use, r), beside(use)
        x = looks(net, use, base, made)
        d, some = D.nodes[net], r.permutation(made.shape[1])[:60]
        left0 = ((made - base @ np.linalg.lstsq(base, made, rcond=None)[0]) ** 2).sum(0)
        for j, k in enumerate(KS):
            for v, node in enumerate((d["T1"][use, :k], d["FLAIR"][use, :k], d[f"average|{k}"][use], np.column_stack([d["T1"][use, :k], d["FLAIR"][use, :k]]))):
                full = np.column_stack([base, node])
                n_free = len(use) - np.linalg.matrix_rank(base) - node.shape[1]
                if n_free <= 10:
                    continue
                left1 = ((made - full @ np.linalg.lstsq(full, made, rcond=None)[0]) ** 2).sum(0)
                p = F_dist.sf((left0 - left1) / node.shape[1] / (left1 / n_free), node.shape[1], n_free)
                differ += int(((p < LEVEL) != x[v, j])[some].sum())
                total += len(some)
    out = {"smallest agreement of the nodes' spaces": min(spaces), "tests that differ, of": [differ, total], "ok": bool(min(spaces) > 1 - 1e-6 and differ == 0)}
    B.write(a.o / "again.json", out)
    print("AGAIN", json.dumps(out), flush=True)


def result(a):
    out = {n: json.loads((a.o / f"{n}.json").read_text()) for n in ("nodes", "again", "choice", "known", "parts", "real")}
    f = out["known"]["false links"]
    all_ = [x for v in f.values() for x in (*v["smallest, largest"], *v["other people's codes, by way to use the scans"])]
    low, high = min(all_), max(all_)
    out["gates"] = {"second look": out["again"]["ok"], "false links, and links with other people's codes, smallest and largest": [low, high], "false links as set": bool(.02 <= low and high <= .04)}
    out["gates"]["may be read"] = bool(out["gates"]["second look"] and out["gates"]["false links as set"])
    B.write(a.o / "result.json", out)
    print("RESULT", json.dumps(out["gates"]), json.dumps(out["known"]["words"]), flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("do", choices=["nodes", "again", "choose", "known", "parts", "real", "result"])
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=6)
    a, t = q.parse_args(), time.time()
    if a.do != "result":
        ready(a)
    globals()[a.do](a)
    print(a.do, f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
