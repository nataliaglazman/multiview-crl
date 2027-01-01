"""Stage 458 (rules: RULES.md): stage 456's comparison under two harder checks: the scanner taken out of codes and markers, and tests that use every number of a code. Saved codes, processor only.

  python hard458.py nodes|again|choose|known|size|real|result O --adni A [--jobs J]

Every test is a sum of squares of the marker along the code's 512 patterns, with weights: k first patterns alike (F test), or all patterns with weight s / (s + r), s a pattern's spread, r the ridge; r without end is the usual kernel (score) test.
O/local keeps one row a person and stays on the cluster; the json files hold group numbers only.
"""
import argparse
import json
import os
import time
from pathlib import Path

import brain434 as B
import engine446 as E
import fair456 as F
import numpy as np
import parcels446 as P
import shared452 as S

CHOOSE, ROUNDS, CHOOSE_ALL, ROUNDS_ALL, DRAWS, REPEATS = (int(v) for v in os.environ.get("S458_SIZES", "200,400,30,60,200,100").split(","))
NETS, KINDS, KS, LEVEL, SHARE, LINE, NOISE, N_TRAIN = F.NETS, F.KINDS, F.KS, F.LEVEL, .16, F.LINE, F.NOISE, F.N_TRAIN
RIDGES = (.01, .1, 1.0, 10.0, 100.0, np.inf)  # times the patterns' mean spread; inf: the kernel test
TESTS = (*(f"first {k}" for k in KS), *("all, ridge " + ("without end" if np.isinf(r) else f"{r:g}") for r in RIDGES))
FEW = len(KS)
VIEWS = F.VIEWS
SCANNER = ("scanner in", "scanner out")
SIZES = {"177": ("unseen", None), "100": ("unseen", 100), "613": ("everyone", None)}
NULL = 8000  # draws for the kernel tests' line
KIN = {  # whole-brain causes: (measures, half)
    "total grey matter": (["ST154SV"], 0), "grey and white matter": (["ST154SV", "ST152SV"], 0), "cortical white matter": (["ST152SV"], 0), "total cortical volume": ("CV", 0),
    "both lateral ventricles": (["ST37SV", "ST96SV"], 1), "mean thickness": ("TA", 1), "total cortical area": ("SA", 1), "lesion load": (["ST128SV"], 1)}
MIXTURES = 8  # random weighted sums of all 253 measures
CURVE = (40, 60, 80, 100, 140, 177)
D = P.D


def call(job):
    return globals()[job[0]](*job[1:])


def go(jobs, n):
    return P.go_with(call, jobs, n)


# --- the codes' patterns ----------------------------------------------------------------------------------------------------------


def classes(d, fit):
    """Site and scan settings of the whole cohort, with classes of at least B.SMALLEST training people; the others together."""
    out = []
    for k in ("site", *B.SETTINGS):
        v = getattr(d, f"lab_{k}")
        names, size = np.unique(v[fit], return_counts=True)
        out += [(v == c).astype(float) for c in names[size >= B.SMALLEST][1:]]
    return np.column_stack([np.ones(len(d.rows)), *out])


def ordered(z, fit):
    """All patterns of z, largest first (spread worked out in `fit`), and their spreads."""
    z = z - z[fit].mean(0)
    s, v = np.linalg.eigh(z[fit].T @ z[fit] / len(fit))
    return (z @ v[:, ::-1]), np.clip(s[::-1], 0, None)


def node_one(a, net):
    d, x, out, note = D.d, F.numbers(a.adni, net), {}, {}
    z = [P.scaled(v, np.arange(N_TRAIN)) for v in x]
    if any(v.shape[1] != 512 for v in z):
        raise SystemExit("a number of a code never changes")
    old = B.take(a.adni / f"stage456/local/{net}.npz")
    train = np.flatnonzero(~d.held)
    g = classes(d, train)
    for how in SCANNER:
        if how == "scanner in":
            y, fit, rows = z, np.arange(N_TRAIN), d.rows
        else:
            y = [v[d.rows] for v in z]
            y = [v - g @ np.linalg.lstsq(g[train], v[train], rcond=None)[0] for v in y]
            note["share of the code that site and settings explain, training people (T1, FLAIR)"] = P.fine([1 - (e[train] ** 2).sum() / ((v[d.rows][train] - v[d.rows][train].mean(0)) ** 2).sum() for e, v in zip(y, z)])
            note["the same, unseen people"] = P.fine([1 - ((e[d.held] - e[d.held].mean(0)) ** 2).sum() / ((v[d.rows][d.held] - v[d.rows][d.held].mean(0)) ** 2).sum() for e, v in zip(y, z)])
            fit, rows = train, slice(None)
        tops = []
        for v, name in zip((*y, (y[0] + y[1]) / 2), ("T1", "FLAIR", "average")):
            t, s = ordered(v, fit)
            out[f"{how}|{name}"], out[f"{how}|{name}|spread"] = t[rows].astype(np.float32), s
            tops.append(t[:, : max(KS)])
        for k in KS:  # as in stage 456: the two scans' first k patterns paired, and their mean
            q = sum(P.paired(P.scaled(tops[0][:, :k], fit), P.scaled(tops[1][:, :k], fit), fit, k))
            out[f"{how}|paired|{k}"] = q[rows].astype(np.float32)
    same = lambda u, v: float(np.linalg.svd(B.span(u - u.mean(0)).T @ B.span(v - v.mean(0)))[1].min())  # noqa: E731
    note["agreement with stage 456's nodes"] = min(same(out[f"scanner in|{v}"][:, :k].astype(float), old[v][:, :k]) for v in ("T1", "FLAIR") for k in (2, 10, 60))
    B.put(a.o / f"local/{net}.npz", **out)
    return net, note


def nodes(a):
    got = dict(go([("node_one", a, n) for n in NETS], a.jobs))
    B.write(a.o / "nodes.json", {"training people with site and settings": int((~D.d.held).sum()), "columns for site and settings": int(classes(D.d, np.flatnonzero(~D.d.held)).shape[1] - 1), "networks": got})
    print("NODES", len(got), min(v["agreement with stage 456's nodes"] for v in got.values()), flush=True)


def ready(a):
    S.ready(argparse.Namespace(o=a.adni / "stage452", adni=a.adni, jobs=a.jobs))
    names = [c["name"] for c in json.loads((a.code / "stage371/measures371.json").read_text())["measures"]]
    D.columns = {k: [names.index(n) for n in v] if isinstance(v, list) else [i for i, n in enumerate(names) if n.endswith(v)] for k, (v, _) in KIN.items()}
    if any(len(v) < 60 for k, v in D.columns.items() if isinstance(KIN[k][0], str)):
        raise SystemExit("measures of the cortex are missing")
    D.mix = np.random.default_rng([458, 0]).standard_normal((len(names), MIXTURES))
    regions = sorted({F.region(m) for m in D.measures if "Ventricle" not in m})
    half = {r: i % 2 for i, r in enumerate(regions)}
    D.half = np.array([half.get(F.region(m), 1) for m in D.measures] + [h for _, h in KIN.values()] + [i % 2 for i in range(MIXTURES)])
    D.kind = np.array([0] * len(D.measures) + [1] * (len(KIN) + MIXTURES))
    D.group = np.array([0] * len(D.measures) + [1] * len(KIN) + [2] * MIXTURES)
    D.nodes = {n: B.take(a.o / f"local/{n}.npz") for n in NETS if (a.o / f"local/{n}.npz").exists()}
    if (a.o / "choice.json").exists():
        D.choice = json.loads((a.o / "choice.json").read_text())["chosen"]


# --- the tests --------------------------------------------------------------------------------------------------------------------------


def nulls(r, free):
    """Squares of a marker without a link along `free` directions, as shares of its whole."""
    u = r.standard_normal((NULL, free), np.float32) ** 2
    return u / u.sum(1, keepdims=True)


def kernel_test(parts, q0, y, total, U):
    """parts: [(patterns of these people, weights)]; the share of y along them, weighted, against the line for markers without a link."""
    got, K = 0, 0
    for t, w in parts:
        t = t * np.sqrt(w)
        t = t - q0 @ (q0.T @ t)
        got, K = got + ((t.T @ y) ** 2).sum(0), K + t @ t.T
    s = np.linalg.eigvalsh(K)[-U.shape[1] :].astype(np.float32)
    line = np.quantile(U @ s, 1 - LEVEL)
    return got / total > line


def weights(s, r):
    m = s.mean()
    return np.ones(len(s)) / m if np.isinf(r) else 1 / (s + r * m)


def looks(d, how, use, base, made, U, want=None):
    """views x tests x markers: is each marker linked with the code, beside base? want: only these kernel tests (view, test) are worked out."""
    q0 = B.span(base)
    y = made - q0 @ (q0.T @ made)
    total, free = (y**2).sum(0), len(use) - q0.shape[1]
    t = {v: d[f"{how}|{v}"][use].astype(np.float64) for v in ("T1", "FLAIR", "average")}
    s = {v: d[f"{how}|{v}|spread"] for v in t}
    out = np.zeros((len(VIEWS), len(TESTS), made.shape[1]), bool)
    room = lambda w: w <= free - 10  # noqa: E731
    ks = [k for k in KS if room(k)]
    for i, v in enumerate(("T1", "FLAIR")):
        out[i, : len(ks)] = F.linked(t[v][:, : max(ks)], base, made, ks)
    for j, k in enumerate(ks):
        out[2, j] = F.linked(d[f"{how}|paired|{k}"][use].astype(np.float64), base, made, (k,))[0]
    two = [k for k in KS if room(2 * k)]
    both = np.stack([t["T1"][:, : max(two)], t["FLAIR"][:, : max(two)]], 2).reshape(len(use), -1)
    out[3, : len(two)] = F.linked(both, base, made, two, 2)
    for j, r in enumerate(RIDGES):
        w = {v: weights(s[v], r) for v in t}
        for i, vs in enumerate((("T1",), ("FLAIR",), ("average",), ("T1", "FLAIR"))):
            if want is not None and (i, FEW + j) not in want:
                continue
            out[i, FEW + j] = kernel_test([(t[v], w[v]) for v in vs], q0, y, total, U)
    return out


# --- made-up markers ----------------------------------------------------------------------------------------------------------------------


def beside(use, how):
    return np.column_stack([P.base_of(use, how == "scanner out"), *P.age_sex(use)])


def causes(use, base):
    d = D.d
    at = np.searchsorted(d.fs_rows, d.rows[use])
    y = [B.drivers(d, use, D.column[: len(D.measures)])] + [B.drivers(d, use, v).sum(1) for v in D.columns.values()]
    z = d.fs_y[at]
    z = (z - z.mean(0)) / z.std(0)
    return E.clean(np.column_stack([*y, z @ D.mix]), base)[0] * np.sqrt(len(use))


def people(size, i, key):
    who, n = SIZES[size]
    r = np.random.default_rng([458, key, list(SIZES).index(size), i])
    return np.sort(r.permutation(D.known[who])[: n or D.size[who]]), r


def markers(use, r):
    """{how: markers}: two draws of noise for every cause; NOISE markers without a cause; NOISE that only the scanner moves (.16 from one site or setting, then noise). The same draws for both ways."""
    out, c = {}, len(D.half)
    raw, plain = [r.standard_normal((len(use), c)) for _ in (0, 1)], r.standard_normal((len(use), 2 * NOISE))
    labels = B.labels(D.d, use)
    pull = labels @ r.standard_normal((labels.shape[1], NOISE)) if labels.shape[1] else r.standard_normal((len(use), NOISE))
    size = lambda x: x * np.sqrt(len(use))  # noqa: E731
    for how in SCANNER:
        base = beside(use, how)
        y = causes(use, base)
        free = [size(E.clean(x, base)[0]) for x in raw]
        n = size(E.clean(plain, base)[0])
        pulled = np.sqrt(SHARE) * size(E.clean(pull, beside(use, "scanner in"))[0]) + np.sqrt(1 - SHARE) * size(E.clean(plain[:, NOISE:], beside(use, "scanner in"))[0])
        out[how] = base, np.column_stack([*(np.sqrt(SHARE) * y + np.sqrt(1 - SHARE) * x for x in free), n[:, :NOISE], pulled])
    return out


def round_one(size, i, key, nets):
    """{net: hows x views x tests x halves of the noise x causes, packed; false links; links of markers that only the scanner moves}, and the same for another person's code."""
    use, r = people(size, i, key)
    made, out, c = markers(use, r), {}, len(D.half)
    U = {how: nulls(r, len(use) - B.span(made[how][0]).shape[1]) for how in SCANNER}
    other = use[r.permutation(len(use))]
    for net in (*nets, "other"):
        x = np.array([looks(D.nodes["c42" if net == "other" else net], how, other if net == "other" else use, *made[how], U[how]) for how in SCANNER])
        out[net] = np.packbits(x[..., : 2 * c].reshape(*x.shape[:3], 2, c)), x[..., 2 * c : 2 * c + NOISE].mean(-1), x[..., 2 * c + NOISE :].mean(-1), x[..., : 2 * c].mean(-1)
    return out


def rounds(size, key, n, jobs, nets):
    shape = (len(SCANNER), len(VIEWS), len(TESTS), 2, len(D.half))
    got = go([("round_one", size, i, key, nets) for i in range(n)], jobs)
    x = {m: np.array([np.unpackbits(g[m][0], count=int(np.prod(shape))).reshape(shape) for g in got]) for m in nets}
    return x, {m: np.mean([g[m][1] for g in got], 0) for m in nets}, {m: np.mean([g[m][2] for g in got], 0) for m in nets}, np.mean([g["other"][3] for g in got], 0)


def nets_for(size):
    return tuple(n for n in NETS if size != "613" or n[0] not in "ntv")


def arms_for(size):
    return {arm: m for arm, m in F.ARMS.items() if size != "613" or arm != "tuned, 2 mm"}


USES = {"few patterns": slice(0, FEW), "best test": slice(0, None)}


def choose(a):
    """For each model apart, by size, way with the scanner, and set of tests: the test for T1, for FLAIR, and for both scans with the better way to join them; on one half of the causes for the other, and on all."""
    chosen, tables = {}, {}
    for size in SIZES:
        x, *_ = rounds(size, 7, CHOOSE_ALL if size == "613" else CHOOSE, a.jobs, nets_for(size))
        for arm, models in arms_for(size).items():
            for m in models:
                z = np.mean([x[n].mean((0, 4)) for n in F.nets_of(arm, m)], 0)  # hows x views x tests x causes
                for h, how in enumerate(SCANNER):
                    for use, on in USES.items():
                        r = chosen.setdefault(size, {}).setdefault(how, {}).setdefault(use, {}).setdefault(arm, {})[m] = {}
                        for name, half in (("half 0", 0), ("half 1", 1), ("all", None)):
                            s = F.kinds(z[h][:, on], half).mean(-1)
                            way = 2 if s[2].max() >= s[3].max() else 3
                            r[name] = {"T1": F.best_of(s[0]), "FLAIR": F.best_of(s[1]), "both": [way, F.best_of(s[way])]}
                    tables[f"{size}|{how}|{arm}|{m}"] = {v: {t: P.fine(F.kinds(z[h, i, j], None).tolist()) for j, t in enumerate(TESTS)} for i, v in enumerate(VIEWS)}
    B.write(a.o / "choice.json", {"tests": TESTS, "ways": VIEWS, "chosen": chosen, "links found on the choosing draws, one place and whole brain": tables})
    say = lambda c: [TESTS[c["T1"]], TESTS[c["FLAIR"]], VIEWS[c["both"][0]], TESTS[c["both"][1]]]  # noqa: E731
    print("CHOICE", json.dumps({f"{arm}|{m}": say(chosen["177"]["scanner out"]["best test"][arm][m]["all"]) for arm in F.ARMS for m in F.ARMS[arm]}), flush=True)


def judged(x, c):
    """x: rounds x views x tests x halves of the noise x causes. Rounds x halves of the noise x kinds, each half of the causes with the test chosen on the other."""
    one, two = [], []
    for half in (0, 1):
        s = c[f"half {1 - half}"]
        at = lambda view, t: F.kinds(x[:, view, t], half)  # noqa: E731
        one.append((at(0, s["T1"]) + at(1, s["FLAIR"])) / 2)
        two.append(at(*s["both"]))
    return {"one scan": np.mean(one, 0), "both scans": np.mean(two, 0)}


def gap(g, factor, lone):
    """g: rounds x copies x halves of the noise x kinds. lone: the spread between copies to be added once more for a model with a single copy, or None."""
    r = B.gap_known(g.mean(-1), factor)
    se = (r["high"] - r["low"]) / 3.92
    if lone is not None:
        se = np.hypot(se, max(lone, g.mean((0, 2, 3)).std(ddof=1)))
    return {"gap": P.fine(r["gap"]), "low": P.fine(r["gap"] - 1.96 * se), "high": P.fine(r["gap"] + 1.96 * se), "one place": P.fine(g[..., 0].mean()), "whole brain": P.fine(g[..., 1].mean()), "copies": P.fine(g.mean((0, 2, 3)).tolist())}


def word(r, sign):
    """The rule for the model that led in stage 456: contrastive with regions (1), the autoencoder with whole-brain codes (-1)."""
    low = r["low"] if sign > 0 else -r["high"]
    if low <= 0 or (len(r["copies"]) == 6 and sum(sign * v > 0 for v in r["copies"]) < 5):
        return "DOESN'T HOLD"
    return "HOLDS" if sign * r["gap"] >= LINE else "SMALLER, BUT THERE"


LEADS = {"regions": ("contrastive's lead with regions", 1), "whole brain": ("the autoencoder's lead with whole-brain codes", -1)}


def known(a):
    out = {"people": {}, "causes: one place, whole brain, by half": [[int(((D.half == h) & (D.kind == k)).sum()) for k in (0, 1)] for h in (0, 1)], "found": {}, "gaps": {}, "words": {}, "every test: one place, whole brain": {}, "every test, by copy": {}, "false links": {}, "markers that only the scanner moves (T1, FLAIR, both; best test)": {}}
    for size, (who, n) in SIZES.items():
        x, false, pulled, other = rounds(size, 1, ROUNDS_ALL if size == "613" else ROUNDS, a.jobs, nets_for(size))
        n, pool = n or D.size[who], len(D.known[who])
        factor = np.sqrt(n / (pool - n))
        out["people"][size] = [n, pool]
        on = other > 0
        out["false links"][size] = {"smallest, largest": P.fine([min(v[on].min() for v in false.values()), max(v[on].max() for v in false.values())]), "other people's codes, scanner out: by way to use the scans": P.fine([v[o].mean() for v, o in zip(other[1], on[1])])}
        for arm, models in arms_for(size).items():
            for m in models:
                nets = F.nets_of(arm, m)
                out["markers that only the scanner moves (T1, FLAIR, both; best test)"][f"{size}|{arm}|{m}"] = {how: P.fine(np.mean([[pulled[q][h][0, c["T1"]], pulled[q][h][1, c["FLAIR"]], pulled[q][h][c["both"][0], c["both"][1]]] for q in nets], 0).tolist()) for h, how in enumerate(SCANNER) for c in [D.choice[size][how]["best test"][arm][m]["all"]]}
                for h, how in enumerate(SCANNER):
                    z = np.mean([x[q][:, h].mean((0, 3)) for q in nets], 0)
                    out["every test: one place, whole brain"][f"{size}|{how}|{arm}|{m}"] = {v: {t: P.fine(F.kinds(z[i, j], None).tolist()) for j, t in enumerate(TESTS)} for i, v in enumerate(VIEWS)}
                    out["every test, by copy"][f"{size}|{how}|{arm}|{m}"] = {q: P.fine(F.kinds(x[q][:, h].mean((0, 3)), None).mean(-1).tolist()) for q in nets}
        for h, how in enumerate(SCANNER):
            for use in USES:
                z = {(arm, m): [judged(x[q][:, h], D.choice[size][how][use][arm][m]) for q in F.nets_of(arm, m)] for arm, models in arms_for(size).items() for m in models}
                for view in ("one scan", "both scans"):
                    g = {k: np.stack([q[view] for q in v], 1) for k, v in z.items()}
                    lone = float(g["whole brain", "autoencoder"].mean((0, 2, 3)).std(ddof=1))
                    for arm, models in arms_for(size).items():
                        q = f"{size}|{how}|{use}|{view}|{arm}"
                        out["found"][q] = {m: dict(zip(("one place", "whole brain", "together"), P.fine([*g[arm, m].mean((0, 1, 2)), g[arm, m].mean()]))) for m in models}
                        out["gaps"][q] = {f"{u} - {v}": gap(g[arm, u] - g[arm, v], factor, lone if g[arm, u].shape[1] != g[arm, v].shape[1] else None) for u, v in (("contrastive", "autoencoder"), ("contrastive", "untrained"), ("autoencoder", "untrained"))}
                        if arm in LEADS:
                            out["words"][f"{size}|{how}|{use}|{view}: {LEADS[arm][0]}"] = word(out["gaps"][q]["contrastive - autoencoder"], LEADS[arm][1])
    B.write(a.o / "known.json", out)
    print("KNOWN", json.dumps({k: v for k, v in out["words"].items() if k.startswith("177|scanner out|best test")}), flush=True)


# --- real links (described) ----------------------------------------------------------------------------------------------------------------


def size_one(n, i):
    """n unseen people drawn from all with codes: is brain - age, - sex found, scanner out, each model with the tests it chose at 177 people? {net: (few patterns, best test) x (T1, FLAIR, both) x (age, sex)}"""
    r = np.random.default_rng([458, 4, n, i])
    use = np.sort(r.permutation(np.flatnonzero(D.d.held))[:n])
    age, sex = P.age_sex(use)
    one, labels = np.ones((n, 1)), B.labels(D.d, use)
    out = {net: np.zeros((2, 3, 2), bool) for net in NETS}
    for j, (y, x) in enumerate(((age, sex), (sex, np.column_stack([age, B.ages(D.d, use)[:, 1]])))):
        base = np.column_stack([one, labels, x])
        U = nulls(r, n - B.span(base).shape[1])
        for net in NETS:
            arm, model = KINDS[net[0]][:2]
            c = D.choice["177"]["scanner out"]["best test"][arm][model]["all"]
            got = looks(D.nodes[net], "scanner out", use, base, y.astype(float), U, {(0, c["T1"]), (1, c["FLAIR"]), tuple(c["both"])})[..., 0]
            for u, k in enumerate(USES):
                c = D.choice["177"]["scanner out"][k][arm][model]["all"]
                out[net][u, :, j] = got[0, c["T1"]], got[1, c["FLAIR"]], got[c["both"][0], c["both"][1]]
    return out


def size(a):
    out = {"unseen people": int(D.d.held.sum()), "draws": DRAWS, "share of draws with the link, by copy": {}}
    for n in CURVE:
        got = go([("size_one", n, i) for i in range(DRAWS)], a.jobs)
        for net in NETS:
            z = np.mean([g[net] for g in got], 0)
            r = out["share of draws with the link, by copy"].setdefault(f"{KINDS[net[0]][0]}|{KINDS[net[0]][1]}|{net}", {})
            for u, k in enumerate(USES):
                for j, y in enumerate(("age", "sex")):
                    r.setdefault(f"{k}|{y}", {})[str(n)] = dict(zip(("T1", "FLAIR", "both"), P.fine(z[u, :, j].tolist())))
    B.write(a.o / "size.json", out)
    print("SIZE", out["unseen people"], flush=True)


def real_one(net, graph, size, how):
    """PC with one brain node of the model's own number of patterns: every link, in everybody and in the share of repeats; and p of each other node with the whole code (best test) beside the covariates, and beside all other nodes too."""
    use, more, base, _ = P.setting(graph)
    arm, model = KINDS[net[0]][:2]
    c, d, n, out = D.choice[size][how], D.nodes[net], len(use), {}
    up = np.triu_indices(len(more) + 1, 1)
    r = np.random.default_rng([458, 5])
    for view in ("T1", "FLAIR", "both"):
        few = c["few patterns"][arm][model]["all"][view]
        way, k = (few[0], KS[few[1]]) if view == "both" else (view, KS[few])
        t1, t2 = d[f"{how}|T1"][use].astype(float), d[f"{how}|FLAIR"][use].astype(float)
        node = d[f"{how}|paired|{k}"][use].astype(float) if way == 2 else np.column_stack([t1[:, :k], t2[:, :k]]) if way == 3 else (t1 if way == "T1" else t2)[:, :k]
        fit = lambda s: E.pc(P.graph_of([node[s]], [x[s] for x in more], base[s], S.DEEP), roots=(1, 2, 3), sink=len(more), alpha=LEVEL)[0][-1][up]  # noqa: E731
        whole = fit(np.arange(n)).astype(int)
        share = np.mean([fit(np.sort(np.random.default_rng([458, 3, i]).permutation(n)[: round(B.PART * n)])) for i in range(REPEATS)], 0)
        best = c["best test"][arm][model]["all"][view]
        i, j = best if view == "both" else (("T1", "FLAIR").index(view), best)
        found = []
        for beside_all in (False, True):
            row = []
            for q, y in enumerate(more):
                q_base = np.column_stack([base, *([x for p, x in enumerate(more) if p != q] if beside_all else more[:2] if q > 1 else [more[1 - q]])])
                row.append(int(looks(d, how, use, q_base, y.astype(float), nulls(r, n - B.span(q_base).shape[1]), {(i, j)})[i, j, 0]))
            found.append(row)
        out[view] = whole, share, found
    return out


def real(a):
    out = {}
    for graph, size_, how in (("unseen", "177", "scanner in"), ("unseen, site and settings", "177", "scanner out"), ("everyone", "613", "scanner in"), ("everyone, site and settings", "613", "scanner out")):
        use, _, _, names = P.setting(graph)
        nets = nets_for(size_)
        got = dict(zip(nets, go([("real_one", n, graph, size_, how) for n in nets], a.jobs)))
        out[graph] = {"people": len(use), "nodes": ["brain", *names], "order": "upper triangle, row by row; age, sex and APOE4 among themselves are never tested", "networks": {
            f"{KINDS[n[0]][0]}|{KINDS[n[0]][1]}|{n}": {v: {"share of repeats, %": np.round(100 * s).astype(int).tolist(), "everybody": w.tolist(), "whole code linked, beside the covariates": f[0], "and beside all other nodes": f[1]} for v, (w, s, f) in got[n].items()} for n in nets}}
    B.write(a.o / "real.json", out)
    print("REAL", len(out), flush=True)


# --- a second look, and the end ----------------------------------------------------------------------------------------------------------------


def again(a):
    """Its own way: the scanner out by group regressions, kernels from the 512 numbers and an inverted matrix, p by dealing out the marker's leftovers anew."""
    d, bad, total, far, r = D.d, 0, 0, 0.0, np.random.default_rng([458, 6])
    train = np.flatnonzero(~d.held)
    g = classes(d, train)
    p_far = []
    for i, net in enumerate(("C42", "A42", "c1", "a2")):
        z = [((v - v[:N_TRAIN].mean(0)) / v[:N_TRAIN].std(0))[d.rows] for v in F.numbers(a.adni, net)]
        coef = np.linalg.pinv(g[train].T @ g[train]) @ g[train].T
        z = [v - g @ (coef @ v[train]) for v in z]
        z.append((z[0] + z[1]) / 2)
        use, q = people("177", i, 5)
        base, made = markers(use, q)["scanner out"]
        U = nulls(q, len(use) - np.linalg.matrix_rank(base))
        x = looks(D.nodes[net], "scanner out", use, base, made, U)
        M = np.eye(len(use)) - base @ np.linalg.pinv(base)
        some = q.permutation(made.shape[1])[:40]
        y = M @ made[:, some]
        deal = np.linalg.svd(M)[0][:, : U.shape[1]]  # directions free of the covariates
        for j, ridge in enumerate(RIDGES):
            for v in range(3):
                c = z[v][train] - z[v][train].mean(0)
                s = c.T @ c / len(train)
                m = np.trace(s) / 512
                w = np.eye(512) / m if np.isinf(ridge) else np.linalg.inv(s + ridge * m * np.eye(512))
                t = z[v][use]
                K = deal.T @ t @ w @ t.T @ deal
                h = deal.T @ y
                stat = (h * (K @ h)).sum(0) / (h**2).sum(0)
                null = q.standard_normal((4000, len(h)))
                null = ((null @ K) * null).sum(1) / (null**2).sum(1)
                p = (1 + (null[:, None] >= stat).sum(0)) / 4001
                sure = np.abs(p - LEVEL) > .012  # the two lines are drawn, each with its own luck
                bad += int(((p < LEVEL) != x[v, FEW + j][some])[sure].sum())
                total += int(sure.sum())
    # the kernel test against dealing the leftovers out anew to other people
    order = np.array([(M @ made[:, some[0]])[q.permutation(len(use))] for _ in range(4000)]).T
    order = M @ order
    null = ((order * (deal @ K @ deal.T @ order)).sum(0)) / (order**2).sum(0)
    line = [float(np.quantile(null, 1 - LEVEL)), float(np.quantile(U @ np.linalg.eigvalsh(K)[-U.shape[1] :], 1 - LEVEL))]
    near = json.loads((a.o / "nodes.json").read_text())["networks"]
    old = min(v["agreement with stage 456's nodes"] for v in near.values())
    out = {"tests that differ, of": [bad, total], "line by people dealt out anew, and as used": line, "smallest agreement with stage 456's nodes": old, "ok": bool(bad == 0 and abs(line[0] / line[1] - 1) < .03 and old > 1 - 1e-5)}
    B.write(a.o / "again.json", out)
    print("AGAIN", json.dumps(out), flush=True)


def result(a):
    out = {n: json.loads((a.o / f"{n}.json").read_text()) for n in ("nodes", "again", "choice", "known", "size", "real")}
    f = out["known"]["false links"]
    v = [x for q in ("177", "100") for x in (*f[q]["smallest, largest"], *f[q]["other people's codes, scanner out: by way to use the scans"])]
    w = [x for x in (*f["613"]["smallest, largest"], *f["613"]["other people's codes, scanner out: by way to use the scans"])]
    out["gates"] = {"second look": out["again"]["ok"], "false links, smallest and largest, 177 and 100": [min(v), max(v)], "false links, 613": [min(w), max(w)], "may be read": bool(out["again"]["ok"] and .02 <= min(v) and max(v) <= .04), "613 may be read": bool(out["again"]["ok"] and .015 <= min(w) and max(w) <= .045)}
    B.write(a.o / "result.json", out)
    print("RESULT", json.dumps(out["gates"]), json.dumps(out["known"]["words"]), flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("do", choices=["nodes", "again", "choose", "known", "size", "real", "result"])
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=6)
    a, t = q.parse_args(), time.time()
    a.code = Path(__file__).resolve().parents[1]
    if a.do != "result":
        ready(a)
    globals()[a.do](a)
    print(a.do, f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
