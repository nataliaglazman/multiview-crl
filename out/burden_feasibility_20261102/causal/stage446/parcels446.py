"""Stage 446 (rules: RULES.md): PC with the 16 parcels' own codes as nodes, beside age, sex, APOE4, the biomarkers and cognition. Each parcel is read from one scan, from the average of both, or by a test that only counts what both scans show.

  python parcels446.py blocks|choose|known|pairs|places|arrows|readings|style|real|result O --adni A [--jobs J]

O/local keeps files with one row a person and stays on the cluster. The json files hold group numbers only.
"""
import argparse
import json
import os
import time
from hashlib import sha256
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import brain434 as B
import engine446 as E
import group_regions as M
import numpy as np

FILES = {**{f"contrastive_{s}": f"stage330/joined/F16_s{s}.npz" for s in (42, 1, 2)}, "autoencoder_42": "stage352/joined/Ap_s42.npz", **{f"untrained_{s}": f"stage330/joined/U16_s{s}.npz" for s in (42, 1, 2)}}
TRAINED = [c for c in FILES if c[0] != "u"]
MODELS = {"contrastive": [c for c in FILES if c[0] == "c"], "autoencoder": ["autoencoder_42"], "untrained": [c for c in FILES if c[0] == "u"]}
VERSIONS = ("T1", "FLAIR", "average", "across", "joined")
MAIN_VERSIONS = VERSIONS[:4]
GROUPED = [f"{n}/{v}" for n in ("contrastive", "contrastive_42", "autoencoder_42") for v in ("T1", "FLAIR", "average")]
G, WIDTH, KS, DEEPS, K_SCAN = 16, 32, (3, 5), (2, 3), 4
CUTS = {"main": "main patterns of each scan, from the training people", "pairs": "best-agreeing pairs, from the training people", "pairs in new people": "ten main patterns from the training people, then the best-agreeing pairs in people no network saw"}
AGREE, WHOLE = .4, (10, 30)
HELD, GAIN = (.04, .08, .16), .3  # shares of a made-up marker that its cause holds: a brain measure; another marker
SUBSETS, CHOOSE, KNOWN, ROUNDS, PLACES, ARROWS, SHUFFLES, NOISE, WORLDS = (int(v) for v in os.environ.get("S446_SIZES", "400,6,16,400,4,20,200,40,200").split(","))
PICKED = 40  # measures and lobes a round
TRIAL = int(os.environ.get("S434_ANY", 0))
GRAPHS = {  # name: (stage 434's set, who, site and scan settings adjusted for)
    "unseen": ("blood", "unseen", False), "everyone": ("blood", "everyone", False), "everyone, with PET": ("all", "everyone", False),
    "unseen, site and settings": ("blood", "unseen", True), "everyone, site and settings": ("blood", "everyone", True)}
STYLE = ("unseen, site and settings", "unseen")
D = SimpleNamespace()


def go(jobs, n):
    with get_context("fork").Pool(n) as pool:
        return pool.map(call, jobs, chunksize=1)


def go_with(f, jobs, n):
    with get_context("fork").Pool(n) as pool:
        return pool.map(f, jobs, chunksize=1)


def call(job):
    return globals()[job[0]](*job[1:])


# --- people and codes ---------------------------------------------------------------------------------------------------


def scaled(x, fit):
    m, sd = x[fit].mean(0), x[fit].std(0)
    on = sd > 1e-6 * sd.max()
    return (x[:, on] - m[on]) / sd[on]


def main_patterns(x, fit, k):
    x = scaled(x, fit)
    return scaled(x @ np.linalg.svd(x[fit], full_matrices=False)[2][:k].T, fit)


def paired(x1, x2, fit, k):
    """The k pairs of patterns, one from each scan, that agree best among the people `fit` (canonical correlation). Size one there."""
    out, q = [], []
    for x in (x1, x2):
        x = x - x[fit].mean(0)
        w, v = np.linalg.eigh(x[fit].T @ x[fit] / len(fit))
        on = w > 1e-8 * w[-1]
        q.append(x @ (v[:, on] / np.sqrt(w[on])))
    u, _, vt = np.linalg.svd(q[0][fit].T @ q[1][fit], full_matrices=False)
    return q[0] @ u[:, :k], q[1] @ vt[:k].T


def agreement(a, b):
    return np.array([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])])


def blocks(a):
    """Each parcel's numbers cut to a few patterns, no label used, three ways; the same for the whole code. Patterns of T1 and of FLAIR always come in pairs."""
    who, record = np.load(a.adni / "stage384/ids.npy").astype(str), {}
    train = np.arange(TRIAL or B.N_TRAIN)
    d = B.cohort(a.adni / "stage434")
    new = d.rows[d.held]
    if np.isin(new, train).any():
        raise SystemExit("an unseen person was trained on")
    agree = {}
    for name, file in FILES.items():
        with np.load(a.adni / file) as f:
            x, ids = (np.concatenate([f[f"{w}_{t}"] for t in ("train", "val", "test")], axis=ax) for w, ax in (("code", 1), ("ids", 0)))
            if len(f["ids_train"]) != len(train):
                raise SystemExit(f"{name}: other training people")
        if x.shape != (2, len(who), G * WIDTH) or not np.isfinite(x).all() or not np.array_equal(ids.astype(str), who):
            raise SystemExit(f"{name}: another size, not finite, other people or another order")
        x, out = x.astype(np.float64), {}
        for k in (*KS, K_SCAN):
            for cut in CUTS if k in KS else ("main",):
                both = np.zeros((2, G, len(who), k))
                for g in range(G):
                    s = [x[v][:, g * WIDTH:(g + 1) * WIDTH] for v in (0, 1)]
                    if cut == "main":
                        both[:, g] = paired(*(main_patterns(v, train, k) for v in s), train, k)
                    elif cut == "pairs":
                        both[:, g] = paired(*(scaled(v, train) for v in s), train, k)
                    else:
                        both[:, g] = paired(*(main_patterns(v, train, 10) for v in s), new, k)
                out[f"{cut}|{k}"] = both[:, :, d.rows]
                agree[f"{cut}|{k}", name] = [np.array([agreement(both[0, g][w], both[1, g][w]) for g in range(G)]) for w in (new, train)]
            out[f"joined|{k}"] = np.array([main_patterns(np.column_stack([x[0][:, g * WIDTH:(g + 1) * WIDTH], x[1][:, g * WIDTH:(g + 1) * WIDTH]]), train, k)[d.rows] for g in range(G)])
        for K in WHOLE:
            two_ = np.array(paired(*(main_patterns(x[v], train, K) for v in (0, 1)), train, K))
            out[f"whole|{K}"] = two_[:, d.rows]
            out[f"whole joined|{K}"] = main_patterns(np.column_stack([x[0], x[1]]), train, K)[d.rows]
            agree[f"whole|{K}", name] = [agreement(two_[0][w], two_[1][w])[None] for w in (new, train)]
        out["raw"] = x[:, d.rows].astype(np.float32)
        B.put(a.o / f"local/{name}.npz", **out)
        record[name] = {"file": file, "sha256": sha256((a.adni / file).read_bytes()).hexdigest()[:12], "people": len(who)}
    B.write(a.o / "record.json", record)
    # a pattern is kept only if its two scans agree by AGREE or more in new people, in all four trained networks; the same number for every network
    out = {"kept patterns a parcel": {}, "agreement of T1 and FLAIR": {}, "rule": f"at least {AGREE} in people no network saw, in every trained network"}
    for q in sorted({q for q, _ in agree}):
        good = np.min([(agree[q, n][0] >= AGREE).sum(1) for n in TRAINED], 0)
        out["kept patterns a parcel"][q] = np.maximum(good, 1).tolist()
        out["agreement of T1 and FLAIR"][q] = {n: {"unseen people": round(float(agree[q, n][0].mean()), 3), "training people": round(float(agree[q, n][1].mean()), 3), "unseen, by pattern": agree[q, n][0].mean(0).round(3).tolist()} for n in FILES}
        out["agreement of T1 and FLAIR"][q]["parcels with fewer than 3 kept"] = int((good < 3).sum()) if "whole" not in q else None
        out["agreement of T1 and FLAIR"][q]["parcels with none"] = int((good < 1).sum())
    B.write(a.o / "patterns.json", out)
    print("BLOCKS", len(record), flush=True)


def load(a):
    D.d = B.cohort(a.adni / "stage434")
    D.code = {n: B.take(a.o / f"local/{n}.npz") for n in FILES}
    D.kept = json.loads((a.o / "patterns.json").read_text())["kept patterns a parcel"]
    if (a.o / "choice.json").exists():
        D.pick = json.loads((a.o / "choice.json").read_text())
    s = json.loads((a.adni / "stage361/score.json").read_text())
    words = json.loads((a.code / "stage156/measure_names.json").read_text())
    names = {words[c["name"]]: i for i, c in enumerate(json.loads((a.code / "stage371/measures371.json").read_text())["measures"]) if c["name"] in words}
    lost = [m for m in s["measures"] if m not in names]
    if lost:
        raise SystemExit(f"{len(lost)} measures not found")
    D.measures, D.lobes = s["measures"], s["lobes"]
    D.column = [names[m] for m in s["measures"]]
    right, wrong = np.array(s["right"], bool), np.array(s["wrong"], bool)
    D.right = np.vstack([right, *(right[js].any(0) for js in D.lobes.values())])
    D.wrong = np.vstack([wrong, *(wrong[js].all(0) for js in D.lobes.values())])
    D.known = {who: np.flatnonzero(D.d.fs & (D.d.held if who == "unseen" else True)) for who in ("unseen", "everyone")}
    D.size = {who: min(len(B.set_of(D.d, "blood", who, "two")), round(.9 * len(D.known[who]))) for who in D.known}


def base_of(use, labels=False):
    d = D.d
    out = [np.ones(len(use))] + ([(~d.held[use]).astype(float)] if not d.held[use].all() else [])
    return np.column_stack([*out, B.ages(d, use)[:, 1]] + ([B.labels(d, use)] if labels else []))  # age's square is always adjusted for


def age_sex(use):
    c = B.ages(D.d, use)
    return [c[:, :1], c[:, 2:]]


def parcels(name, use, cut):
    """Each parcel's kept patterns. name: model_seed/T1, /FLAIR, /average (of the pairs), /joined (both scans' numbers in one block), /across (a pair: T1's and FLAIR's)."""
    name, view = name.split("/")
    kept = D.kept[cut]
    if view == "joined":
        return [x[use][:, :w] for x, w in zip(D.code[name][f"joined|{cut.split('|')[1]}"], kept)]
    x1, x2 = ([x[use][:, :w] for x, w in zip(v, kept)] for v in D.code[name][cut])
    return x1 if view == "T1" else x2 if view == "FLAIR" else [p + q for p, q in zip(x1, x2)] if view == "average" else (x1, x2)


def graph_of(P, more, base, deep, y=None):
    """P as parcels() gives it. more: the other nodes. y: with it, a list of graphs with one more node each."""
    if isinstance(P, tuple):
        t = E.Across(*P, np.column_stack(more), base, deep, y)
        return t if y is None else t.more()
    t = E.Graph(P + more, base, deep)
    return t if y is None else t.more(y, base)


def runs_of(model, use, cut):
    """The runs that the group rule reads together: one seed, or all three (contrastive/T1). The rule needs equally wide parcels, so each parcel keeps all its patterns here."""
    name, view = model.split("/")
    out = []
    for n in MODELS.get(name, [name]):
        x = D.code[n][cut]
        x = x[0] if view == "T1" else x[1] if view == "FLAIR" else x[0] + x[1]
        out.append(np.column_stack([v[use] for v in x]))
    return out


def drawn(who, i, key=1):
    """People for one round of made-up markers: as many as the real graph has, drawn from those with FreeSurfer's measures. With their measures and lobes, free of age and sex, size one."""
    r = np.random.default_rng([446, key, who == "unseen", i])
    use = np.sort(r.permutation(D.known[who])[: D.size[who]])
    base = np.column_stack([base_of(use), *age_sex(use)])
    y = B.drivers(D.d, use, D.column)
    y = np.column_stack([y, *(y[:, js].sum(1) for js in D.lobes.values())])
    return r, use, E.clean(y, base)[0] * np.sqrt(len(use))


def noise(r, use, m):
    base = np.column_stack([base_of(use), *age_sex(use)])
    return E.clean(r.standard_normal((len(use), m)), base)[0] * np.sqrt(len(use))


# --- where the answer is known --------------------------------------------------------------------------------------------


def markers(r, use, y, shares=HELD):
    """Made-up markers that hold these shares of a measure, for PICKED of the measures and lobes; then NOISE markers without a cause."""
    pick = np.sort(r.permutation(y.shape[1])[:PICKED])
    return pick, np.column_stack([np.sqrt(h) * y[:, pick] + np.sqrt(1 - h) * noise(r, use, len(pick)) for h in shares] + [noise(r, use, NOISE)])


def known_one(name, who, i, cut, shares, key):
    """PC with the parcels, age, sex and one made-up marker at a time: the parcels it is linked to beside at most 2 and at most 3 other nodes. Also one parcel's people shuffled: its links to the other 15."""
    r, use, y = drawn(who, i, key)
    pick, made = markers(r, use, y, shares)
    off, turn = r.integers(G), r.permutation(len(use))
    P, base, more = parcels(name, use, cut), base_of(use), age_sex(use)
    link = np.array([np.array(E.pc(x, roots=(G, G + 1))[0])[list(DEEPS), -1, :G] for x in graph_of(P, more, base, max(DEEPS), made)])
    for x in P if isinstance(P, tuple) else (P,):
        x[off] = x[off][turn]
    t = graph_of(P, more, base, max(DEEPS))
    steps = np.array(E.pc(t, roots=(G, G + 1))[0])
    alone = np.mean([t.p(off, j, np.zeros(1, int))[0] < E.ALPHA for j in range(G) if j != off])
    return pick, link, np.r_[alone, [np.delete(steps[s, off, :G], off).mean() for s in DEEPS]]


def judge(link, pick):
    """link: markers x parcels; pick: the measure or lobe of each marker. The shares of markers linked to a right parcel, only to wrong or neighbouring ones, only to wrong ones, to none; and wrong parcels a graph."""
    R, W = D.right[pick], D.wrong[pick]
    right, wrong = (link & R).any(-1), (link & W).any(-1)
    any_ = link.any(-1)
    only = (link & ~W).any(-1)
    return {"a right parcel": right, "only others": any_ & ~right, "only wrong ones": any_ & ~only, "none": ~any_, "a wrong parcel too or alone": wrong, "wrong parcels a graph": (link & W).sum(-1)}


def fine(x):
    return np.round(np.asarray(x, float), 4).tolist()


def tell(got, shares):
    """got: rounds of known_one. By depth: what markers with a cause are linked to, false links of markers without one, and a shuffled parcel's links."""
    out = []
    for di in range(len(DEEPS)):
        r = {"share held": {}}
        for h, share in enumerate(shares):
            pick = np.concatenate([p for p, _, _ in got])
            link = np.concatenate([x[h * len(p):(h + 1) * len(p), di] for p, x, _ in got]).astype(bool)
            j, one = judge(link, pick), pick < len(D.measures)
            r["share held"][str(share)] = {"measures": {w: fine(v[one].mean()) for w, v in j.items()}, "lobes": {w: fine(v[~one].mean()) if (~one).any() else None for w, v in j.items()}}
        none = np.concatenate([x[len(shares) * len(p):, di] for p, x, _ in got])
        r["no cause"] = {"false links per link": fine(none.mean()), "graphs with a false link": fine(none.any(-1).mean())}
        r["parcel shuffled"] = {"linked after PC": fine(np.mean([b[1 + di] for _, _, b in got])), "p below .05 alone": fine(np.mean([b[0] for _, _, b in got]))}
        out.append(r)
    return out


def choose(a):
    """How to cut the codes, how many patterns, and how many other nodes at most: the best 'a right parcel' minus 'a wrong parcel too or alone' for measures that hold .16 of a marker, 177 unseen people, mean of one scan (T1, FLAIR) and across scans, of the two seed-42 networks. Settings with a false-link rate over .06 are out. Within .01: fewer patterns, then the simpler cut, then fewer other nodes."""
    nets, cuts = ("contrastive_42", "autoencoder_42"), [f"{c}|{k}" for k in KS for c in CUTS]
    jobs = [("known_one", f"{n}/{v}", "unseen", i, q, (.16,), 7) for q in cuts for n in nets for v in ("T1", "FLAIR", "across") for i in range(CHOOSE)]
    res, got = go(jobs, a.jobs), {}
    for j, x in zip(jobs, res):
        got.setdefault((j[4], j[1]), []).append(x)
    rows = {}
    for q in cuts:
        t = {f"{n}/{v}": tell(got[q, f"{n}/{v}"], (.16,)) for n in nets for v in ("T1", "FLAIR", "across")}
        for di, deep in enumerate(DEEPS):
            s = {m: x[di]["share held"]["0.16"]["measures"]["a right parcel"] - x[di]["share held"]["0.16"]["measures"]["a wrong parcel too or alone"] for m, x in t.items()}
            score = np.mean([np.mean([(s[f"{n}/T1"] + s[f"{n}/FLAIR"]) / 2, s[f"{n}/across"]]) for n in nets])
            rows[q, deep] = float(score), max(x[di]["no cause"]["false links per link"] for x in t.values()), s
    fair = {q: v for q, v in rows.items() if v[1] <= .06}
    if not fair:
        raise SystemExit("too many false links in every setting")
    best = max(v[0] for v in fair.values())
    cut, deep = min((q for q, v in fair.items() if v[0] >= best - .01), key=lambda q: (int(q[0].split("|")[1]), list(CUTS).index(q[0].split("|")[0]), q[1]))
    B.write(a.o / "choice.json", {"cut": cut, "patterns a parcel": D.kept[cut], "deep": deep, "scores": {f"{q}, beside at most {d}": {"score": round(v[0], 4), "largest false-link rate": v[1], "each": {m: round(x, 3) for m, x in v[2].items()}} for (q, d), v in rows.items()}})
    print("CHOICE", cut, deep, flush=True)


def known(a):
    """Arm 3: made-up markers of one measure or lobe, or of nothing, at the chosen setting."""
    di, out, got = DEEPS.index(D.pick["deep"]), {}, {}
    jobs = [("known_one", f"{n}/{v}", who, i, D.pick["cut"], HELD, 1) for n in TRAINED for who in D.known for v in VERSIONS if who == "unseen" or v != "across" for i in range(KNOWN)]
    for j, x in zip(jobs, go(jobs, a.jobs)):
        got.setdefault((j[1], j[2]), []).append(x)
    for (n, who), x in got.items():
        out[f"{n}|{who}"] = {"people": D.size[who], "of": len(D.known[who]), "markers a share": sum(len(p) for p, _, _ in x), **tell(x, HELD)[di]}
    B.write(a.o / "known.json", out)
    print("KNOWN", len(out), flush=True)


# --- two made-up markers with a common cause -----------------------------------------------------------------------------------

CAUSES, TRUE, INNER = (.3, .5), (0, .04, .08, .16), 60
GRID = np.r_[np.logspace(-12, -3, 37), np.linspace(.002, .5, 80), .05]
BLOCKS = ("whole code, 10 patterns", "whole code, 30 patterns", "16 parcels")


def beside(y1, y2, S, base, n_free):
    """p of y1 against y2 (column by column), beside S. S: nothing, one block, or a pair of blocks (T1's, FLAIR's): then the test across scans."""
    if not isinstance(S, tuple):
        if S is not None:
            q = B.span(S - base @ (base.T @ S))
            y1, y2, n_free = y1 - q @ (q.T @ y1), y2 - q @ (q.T @ y2), n_free - q.shape[1]
        r2 = (y1 * y2).sum(0) ** 2 / (y1**2).sum(0) / (y2**2).sum(0)
        return B.p_of(np.log1p(-r2), 1, 1, n_free)
    s1, s2 = (s - base @ (base.T @ s) for s in S)
    M = np.linalg.inv(s2.T @ s1)
    v = lambda y: y - s2 @ (M.T @ (s1.T @ y))  # noqa: E731, y seen with FLAIR: S's part in FLAIR, found through T1
    u = lambda y: y - s1 @ (M @ (s2.T @ y))  # noqa: E731
    from scipy.stats import chi2
    ps = []
    for a_, b_ in ((v(y1), u(y2)), (u(y1), v(y2))):
        r2 = np.clip((a_ * b_).sum(0) ** 2 / (a_**2).sum(0) / (b_**2).sum(0), 0, 1 - 1e-12)
        ps.append(chi2.sf(-(n_free - s1.shape[1] - 1.5) * np.log1p(-r2), 1))
    return np.minimum(1, 2 * np.minimum(*ps))


def pairs_one(first, last):
    """Arm 2. The same people and the same noise for every code. wrong: share of tests below each cutoff for two markers that only share a measure; true: for two markers with a real link of 0, .04, .08, .16 and no shared cause."""
    from brain434 import seven_at
    out = []
    for i in range(first, last):
        r = np.random.default_rng([446, 8, i])
        use = np.sort(r.permutation(D.known["unseen"])[: D.size["unseen"]])
        n, base = len(use), B.span(np.column_stack([base_of(use), *age_sex(use)]))
        free = n - base.shape[1]
        x = np.repeat(E.clean(B.drivers(D.d, use, seven_at()), base)[0] * np.sqrt(n), INNER, 1)
        m, made = x.shape[1], []
        for h in CAUSES:
            made.append((np.sqrt(h) * x + np.sqrt(1 - h) * noise(r, use, m), np.sqrt(h) * x + np.sqrt(1 - h) * noise(r, use, m)))
        for t in TRUE:
            e1, e2 = noise(r, use, m), noise(r, use, m)
            made.append((e1, np.sqrt(t) * e1 + np.sqrt(1 - t) * e2))
        row = {}
        def add(name, S, own=False):  # noqa: E306
            p = []
            for y1, y2 in made:
                if own:
                    y1, y2 = (y - x * (x * y).sum(0) / (x**2).sum(0) for y in (y1, y2))
                p.append(beside(y1, y2, S, base, free - own).reshape(7, INNER))
            row[name] = np.array([[(q <= c).mean(1) for c in GRID] for q in p]).transpose(0, 2, 1)  # kinds x measures x cutoffs
        add("nothing", None)
        add("the measure itself", None, True)
        for c in TRAINED:
            for bl in BLOCKS:
                if bl == BLOCKS[2]:
                    P = {v: parcels(f"{c}/{v}", use, D.pick["cut"]) for v in VERSIONS}
                    P = {v: tuple(np.column_stack(q) for q in w) if v == "across" else np.column_stack(w) for v, w in P.items()}
                else:
                    K = int(bl.split(", ")[1].split()[0])
                    w = [s[use][:, : D.kept[f"whole|{K}"][0]] for s in D.code[c][f"whole|{K}"]]
                    P = {"T1": w[0], "FLAIR": w[1], "average": w[0] + w[1], "across": tuple(w), "joined": D.code[c][f"whole joined|{K}"][use][:, : D.kept[f"whole|{K}"][0]]}
                for v, S in P.items():
                    add(f"{c}/{v}|{bl}", S)
        out.append(row)
    return out


def at_same(true, wrong, want):
    """The cutoff at which the true link is found as often as `want`, and the wrong link left there."""
    o = np.argsort(GRID[:-1])
    t, w = true[o], wrong[o]
    if t[-1] < want:
        return np.nan, np.nan
    i = max(int(np.argmax(t >= want)), 1)
    q = np.clip((want - t[i - 1]) / max(t[i] - t[i - 1], 1e-12), 0, 1)
    return GRID[:-1][o][i - 1] + q * (GRID[:-1][o][i] - GRID[:-1][o][i - 1]), w[i - 1] + q * (w[i] - w[i - 1])


def pairs(a):
    step = 5
    rows = [x for g in go([("pairs_one", i, min(i + step, ROUNDS)) for i in range(0, ROUNDS, step)], a.jobs) for x in g]
    names, five = list(rows[0]), len(GRID) - 1
    X = {n: np.array([x[n] for x in rows]) for n in names}  # rounds x kinds x measures x cutoffs
    kinds = [*(f"wrong link, common cause {h}" for h in CAUSES), *(f"true link {t}" for t in TRUE)]
    pool, n = len(D.known["unseen"]), D.size["unseen"]
    out = {"people": n, "of": pool, "rounds": ROUNDS, "found at .05": {q: {k: fine(X[q][:, i, :, five].mean()) for i, k in enumerate(kinds)} for q in names},
           "wrong link of .3 by measure": {q: fine(X[q][:, 0, :, five].mean(0)) for q in names}, "R2": {}}
    factor = np.sqrt(n / max(pool - n, 1))
    ti = 2 + TRUE.index(.08)
    drop = {}
    for bl in BLOCKS:
        for model in ("contrastive", "autoencoder"):
            for other in ("one scan", "average"):
                per = []
                for c in MODELS[model]:
                    me, vs = X[f"{c}/across|{bl}"], [X[f"{c}/{v}|{bl}"] for v in (("T1", "FLAIR") if other == "one scan" else ("average",))]
                    d = []
                    for v in vs:
                        cut, _ = at_same(v[:, ti].mean((0, 1)), v[:, 0].mean((0, 1)), me[:, ti, :, five].mean())
                        if np.isnan(cut):
                            d.append(np.full(len(me), np.nan))
                            continue
                        o = np.argsort(GRID[:-1])
                        d.append(np.array([np.interp(cut, GRID[:-1][o], q[o]) for q in v[:, 0].mean(1)[:, :-1]]))
                    per.append([me[:, 0, :, five].mean(1), np.mean(d, 0)])
                per = np.array(per)  # copies x (across, other) x rounds
                g = per[:, 0] - per[:, 1]
                se = np.hypot(factor * g.mean(0).std(ddof=1), g.mean(1).std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0)
                v = {"across scans, wrong link left": fine(per[:, 0].mean()), f"{other}, wrong link left at the same share of true links": fine(per[:, 1].mean()), "difference": fine(g.mean()), "low": fine(g.mean() - 1.96 * se), "high": fine(g.mean() + 1.96 * se), "copies": len(g)}
                v["true link of .08 found, across scans"] = fine(np.mean([X[f"{c}/across|{bl}"][:, ti, :, five].mean() for c in MODELS[model]]))
                if other == "average":
                    v["word"] = "can't tell" if not np.isfinite(g.mean()) else "PASS" if g.mean() <= -.1 and g.mean() + 1.96 * se < 0 else "FAIL"
                drop[bl, model, other] = g
                out["R2"][f"{model}|{bl}|against {other}"] = v
        e, c = drop[bl, "autoencoder", "average"], drop[bl, "contrastive", "average"]
        g = e.mean(0) - c.mean(0)
        se = np.hypot(factor * g.std(ddof=1), c.mean(1).std(ddof=1) / np.sqrt(len(c)))
        out[f"R3, autoencoder's change minus contrastive's|{bl}"] = {"difference": fine(g.mean()), "low": fine(g.mean() - 1.96 * se), "high": fine(g.mean() + 1.96 * se), "note": "one autoencoder copy: its training luck is not in the interval"}
    B.write(a.o / "pairs.json", out)
    print("PAIRS", len(names), flush=True)


# --- how much of a measure one scan's reading holds ------------------------------------------------------------------------------


def ridge(x, y, new):
    """Ridge regression on standardised numbers, the penalty by leave-one-out for each measure."""
    m, sd = x.mean(0), x.std(0) + 1e-9
    x, new, my = (x - m) / sd, (new - m) / sd, y.mean(0)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    q, best = u.T @ (y - my), None
    for g in np.logspace(0, 6, 25):
        f = s**2 / (s**2 + g)
        h = (u**2 * f).sum(1) + 1 / len(x)
        e = (((y - my - u @ (f[:, None] * q)) / (1 - h)[:, None]) ** 2).sum(0)
        w = vt.T @ ((s / (s**2 + g))[:, None] * q)
        if best is None:
            best, coef = e, w
        else:
            better = e < best
            best, coef = np.where(better, e, best), np.where(better, w, coef)
    return my + new @ coef


def reading_one(name):
    from brain434 import seven_at
    d = D.d
    fit, new = np.flatnonzero(d.fs & ~d.held), np.flatnonzero(d.fs & d.held)
    cols = [*seven_at(), *D.column]
    y = np.column_stack([B.normal(v) for v in B.drivers(d, np.r_[fit, new], cols).T])
    c = E.clean(y[len(fit):], np.column_stack([base_of(new), *age_sex(new)]))[0]
    x = D.code[name]["raw"].astype(np.float64)
    r = [ridge(x[v][fit], y[: len(fit)], x[v][new]) for v in (0, 1)]
    out = []
    for adjust in (False, True):
        t, (a_, b_) = (c, (E.clean(v, np.column_stack([base_of(new), *age_sex(new)]))[0] for v in r)) if adjust else (E.clean(y[len(fit):], np.ones((len(new), 1)))[0], (E.clean(v, np.ones((len(new), 1)))[0] for v in r))
        out.append([(a_ * t).sum(0), (b_ * t).sum(0), (a_ * b_).sum(0), a_[:, :7].T @ a_[:, :7], a_[:, :7].T @ b_[:, :7], b_[:, :7].T @ b_[:, :7], t[:, :7].T @ t[:, :7]])
    return out


def readings(a):
    """Arm 4. By r(T1 reading, measure) x r(FLAIR reading, measure) / r(T1 reading, FLAIR reading), as a ratio of sums over measures: what one scan's reading holds, what its own noise hides, what the code misses."""
    got, out = dict(zip(FILES, go([("reading_one", n) for n in FILES], a.jobs))), {}
    for name, r in got.items():
        out[name] = {}
        for title, v in zip(("as it is", "beside age and sex"), r):
            for what, s in (("the seven measures", slice(0, 7)), ("156 measures", slice(7, None))):
                a_, b_, c_ = (q[s] for q in v[:3])
                one, both = float((a_ * b_).mean()), float((a_ * b_).sum() / c_.sum())
                out[name][f"{what}, {title}"] = {"one scan holds": round(one, 3), "hidden by one scan's noise": round(both - one, 3), "missing": round(1 - both, 3)}
            i, j = list(B.SEVEN).index("ventricle"), list(B.SEVEN).index("thalamus")
            out[name][f"ventricle with thalamus, {title}"] = {"measured": round(float(v[6][i, j]), 3), "both read from T1": round(float(v[3][i, j]), 3), "both read from FLAIR": round(float(v[5][i, j]), 3), "ventricle T1, thalamus FLAIR": round(float(v[4][i, j]), 3), "ventricle FLAIR, thalamus T1": round(float(v[4][j, i]), 3)}
    B.write(a.o / "readings.json", out)
    print("READINGS", len(out), flush=True)


# --- the group rule, and arrows, on made-up markers ---------------------------------------------------------------------------------


def places_one(model, who, i, cut):
    """Stage 361's group rule on the same kind of made-up markers: which parcels are named."""
    r, use, y = drawn(who, i, 1)
    pick, made = markers(r, use, y)
    z = np.column_stack([base_of(use)[:, 1:], *age_sex(use)])
    return pick, np.array([M.name_groups(runs_of(model, use, cut), made, z, k=int(cut.split("|")[1]), test=t)[0] for t in ("plain", "sensitive")])


def places(a):
    jobs, got, out = [("places_one", n, who, i, D.pick["cut"]) for n in GROUPED for who in D.known for i in range(PLACES)], {}, {}
    for j, x in zip(jobs, go(jobs, a.jobs)):
        got.setdefault((j[1], j[2]), []).append(x)
    for (n, who), x in got.items():
        for t, test in enumerate(("plain", "sensitive")):
            r, pick = {}, np.concatenate([p for p, _ in x])
            for h, share in enumerate(HELD):
                link = np.concatenate([v[t, h * len(p):(h + 1) * len(p)] for p, v in x])
                size, j, one = link.sum(-1), judge(link, pick), pick < len(D.measures)
                small = (size > 0) & (size <= 8)
                r[str(share)] = {w: {"named": fine((size[s] > 0).mean()), "at most 8 parcels, a right one among them": fine((small & j["a right parcel"])[s].mean()), "at most 8 parcels, only wrong ones": fine((small & j["only wrong ones"])[s].mean()), "parcels in a group": fine(size[s & (size > 0)].mean() if (s & (size > 0)).any() else 0)}
                                 for w, s in (("measures", one), ("lobes", ~one)) if s.any()}
            r["no cause, named"] = fine(np.concatenate([v[t, len(HELD) * len(p):] for p, v in x]).any(-1).mean())
            out[f"{n}|{who}|{test}"] = r
    B.write(a.o / "places.json", out)
    print("PLACES", len(out), flush=True)


KINDS = {"chain": "brain -> A -> B", "fork": "A <- brain -> B", "collider": "brain -> A <- B"}


def arrows_one(name, who, i, cut, deep):
    """Two made-up markers beside the parcels: a chain, a fork and a collider. Every arrow PC draws at a made-up marker is right or wrong. Counted by strength of the brain's part (.16, .5) and by kind."""
    r, use, y = drawn(who, i, 2)
    s, out = np.sqrt, np.zeros((2, 3, 2, 3))  # strength, kind, marker with parcel or marker with marker: arrows right, wrong, links without an arrow
    base, more = base_of(use), age_sex(use)
    for c, h in enumerate((.16, .5)):
        for q, kind in enumerate(KINDS):
            x = y[:, r.integers(y.shape[1])]
            e1, e2 = noise(r, use, 2).T
            if kind == "chain":
                A = s(h) * x + s(1 - h) * e1
                Z = s(GAIN) * A + s(1 - GAIN) * e2
            elif kind == "fork":
                A, Z = s(h) * x + s(1 - h) * e1, s(h) * x + s(1 - h) * e2
            else:
                Z = e2
                A = s(h) * x + s(GAIN) * Z + s(max(1 - h - GAIN, 0)) * e1
            g = graph_of(parcels(name, use, cut), [*more, A[:, None], Z[:, None]], base, deep)
            steps, sep = E.pc(g, roots=(G, G + 1))
            near, o = steps[-1], E.arrows(steps[-1], sep, roots=(G, G + 1))
            a_, z_ = G + 2, G + 3
            for v in (a_, z_):
                out[c, q, 0] += [o[:G, v].sum(), o[v, :G].sum(), (near[:G, v] & ~o[:G, v] & ~o[v, :G]).sum()]
            true = {"chain": (a_, z_), "fork": None, "collider": (z_, a_)}[kind]
            if near[a_, z_]:
                ok = true is not None and o[true]
                out[c, q, 1] += [ok, (o[a_, z_] or o[z_, a_]) and not ok, not (o[a_, z_] or o[z_, a_])]
    return out


def arrows(a):
    jobs = [("arrows_one", f"{n}/{v}", who, i, D.pick["cut"], D.pick["deep"]) for n in TRAINED for who in D.known for v in MAIN_VERSIONS if who == "unseen" or v != "across" for i in range(ARROWS)]
    got, out = go(jobs, a.jobs), {"drawn in the main picture": {}}
    for who, view in dict.fromkeys((j[2], j[1].split("/")[1]) for j in jobs):
        x = np.sum([v for v, j in zip(got, jobs) if j[2] == who and j[1].endswith(view)], 0)
        for ci, h in enumerate((.16, .5)):
            for wi, what in enumerate(("marker and parcel", "marker and marker")):
                rows = {**dict(zip(KINDS, x[ci, :, wi])), "all": x[ci, :, wi].sum(0)}
                out[f"{who}|{view}|{h}|{what}"] = {q: {"arrows": int(v[0] + v[1]), "right": round(float(v[0] / max(v[0] + v[1], 1)), 4), "links without an arrow": int(v[2])} for q, v in rows.items()}
        t = x[0].sum((0, 1))
        out["drawn in the main picture"][f"{who}|{view}"] = {"arrows": int(t[0] + t[1]), "right": round(float(t[0] / max(t[0] + t[1], 1)), 4), "at least .80 right": bool(t[0] >= .8 * max(t[0] + t[1], 1))}
    B.write(a.o / "arrows.json", out)
    print("ARROWS", json.dumps(out["drawn in the main picture"]), flush=True)


# --- the real graphs --------------------------------------------------------------------------------------------------------


def setting(graph):
    which, who, labels = GRAPHS[graph]
    use = B.set_of(D.d, which, who, "two")
    nodes = B.table_of(D.d, which, use, "two")[0]
    nodes, base = [*age_sex(use), *nodes[2:]], base_of(use, labels)
    return use, nodes, base, ["age", "sex", "APOE4", *B.GRAPHS[which], "cognition"]


def one_graph(P, more, base, deep, alpha=E.ALPHA):
    t = graph_of(P, more, base, deep)
    r = dict(roots=(G, G + 1, G + 2), sink=t.m - 1)
    steps, sep = E.pc(t, alpha=alpha, **r)
    return steps[-1], E.arrows(steps[-1], sep, **r), t


def real_one(name, graph, cut, deep, first, last):
    """Repeats first..last with 80% of the people, the same people for every code. first -1: everyone."""
    use, more, base, _ = setting(graph)
    P, n = parcels(name, use, cut), len(use)
    if first < 0:
        near, o, t = one_graph(P, more, base, deep)
        strict = E.pc(t, roots=(G, G + 1, G + 2), sink=t.m - 1, alpha=.01)[0][-1]
        with_age = np.array([sum(1 << j for j in (G, G + 1))])
        alone = [[float(t.p(g, j, with_age)[0]) for j in range(G + 2, t.m)] for g in range(G)]
        return near, o, strict, alone
    near = np.zeros((G + len(more),) * 2)
    o = near.copy()
    for i in range(first, last):
        w = np.sort(np.random.default_rng([446, 3, list(GRAPHS).index(graph), i]).permutation(n)[: round(B.PART * n)])
        x, y, _ = one_graph(tuple([p[w] for p in q] for q in P) if isinstance(P, tuple) else [p[w] for p in P], [m[w] for m in more], base[w], deep)
        near += x
        o += y
    return near, o


def shuffled_one(name, graph, cut, deep, i):
    """All parcels handed to other people together: links between parcels and the other nodes can only be chance."""
    use, more, base, _ = setting(graph)
    w = np.random.default_rng([446, 4, i]).permutation(len(use))
    P = parcels(name, use, cut)
    return one_graph(tuple([p[w] for p in q] for q in P) if isinstance(P, tuple) else [p[w] for p in P], more, base, deep)[0][:G, G:]


def marker_places(model, graph, cut):
    """The group rule for each marker and cognition; age, sex and APOE4 always adjusted for."""
    use, more, base, names = setting(graph)
    z = np.column_stack([base[:, 1:], *more[:3]])
    runs, k = runs_of(model, use, cut), int(cut.split("|")[1])
    out = {}
    for test in ("plain", "sensitive"):
        named, p = M.name_groups(runs, np.column_stack(more[3:]), z, k=k, test=test)
        out[test] = {m: {"parcels": np.flatnonzero(g).tolist(), "p": float(f"{q:.3g}")} for m, g, q in zip(names[3:], named, p)}
    return out


def real(a):
    k, deep, step = D.pick["cut"], D.pick["deep"], 25
    every = [f"{n}/{v}" for n in [*TRAINED, "untrained_42"] for v in VERSIONS]
    reps = {n: SUBSETS // 4 if n[0] == "u" or n.endswith("joined") else SUBSETS for n in every}
    pairs_ = [(n, g) for n in every for g in GRAPHS if g.startswith("unseen") or not n.endswith("across")]  # training people's errors are shared by both scans
    jobs = [("real_one", n, g, k, deep, -1, 0) for n, g in pairs_] + [("real_one", n, g, k, deep, i, min(i + step, reps[n])) for n, g in pairs_ for i in range(0, reps[n], step)]
    jobs += [("shuffled_one", f"{n}/{v}", g, k, deep, i) for n in ("contrastive_42", "autoencoder_42") for v in VERSIONS for g in ("unseen", "everyone") if g == "unseen" or v != "across" for i in range(SHUFFLES)]
    jobs += [("marker_places", n, g, k) for n in GROUPED for g in GRAPHS]
    got, out = {}, {"graphs": {}, "shuffled": {}, "places": {}}
    for j, r in zip(jobs, go(jobs, a.jobs)):
        got.setdefault((j[0], j[1], j[2], j[0] == "real_one" and j[5] < 0), []).append(r)
    for g in GRAPHS:
        use, _, base, names = setting(g)
        out["graphs"][g] = {"people": len(use), "columns always adjusted for": int(base.shape[1]), "nodes": [f"g{i:02d}" for i in range(G)] + names, "codes": {}}
        for n in [n for n, h in pairs_ if h == g]:
            near, o, strict, alone = got["real_one", n, g, True][0]
            x, y = (np.sum([r[i] for r in got["real_one", n, g, False]], 0) / reps[n] for i in (0, 1))
            out["graphs"][g]["codes"][n] = {"links": near.astype(int).tolist(), "arrows": o.astype(int).tolist(), "links at .01": strict.astype(int).tolist(), "p of parcels with APOE4, markers, cognition, only age and sex beside": [[float(f"{v:.3g}") for v in r] for r in alone], "share": fine(x), "arrow share": fine(y), "repeats": reps[n]}
        cs = out["graphs"][g]["codes"]
        if g.startswith("unseen"):
            out["graphs"][g]["in at least half of the repeats of one scan, and not across scans"] = {n: [[i, j] for i, j in combinations(range(G + len(names)), 2) if (cs[f"{n}/T1"]["share"][i][j] + cs[f"{n}/FLAIR"]["share"][i][j]) / 2 >= .5 > cs[f"{n}/across"]["share"][i][j]] for n in TRAINED}
        for n in GROUPED:
            out["places"][f"{n}|{g}"] = got["marker_places", n, g, False][0]
    for (kind, n, g, _), r in got.items():
        if kind == "shuffled_one":
            out["shuffled"][f"{n}|{g}"] = fine(np.mean(r))
    B.write(a.o / "real.json", out)
    print("REAL", len(jobs), flush=True)


# --- within one scan or across both ---------------------------------------------------------------------------------------------


def strength(c, n_free):
    """c: correlations of 32 blocks of K_SCAN columns (16 parcels in T1, then in FLAIR). For every two blocks the mean squared canonical correlation, freed of what chance gives."""
    k = K_SCAN
    c = c.reshape(2 * G, k, 2 * G, k).swapaxes(1, 2)
    w = np.linalg.inv(np.linalg.cholesky(c[range(2 * G), range(2 * G)]))
    x = np.einsum("aij,abjk,blk->abil", w, c, w)
    v = (x**2).sum((2, 3)) / k
    return (v - k / n_free) / (1 - k / n_free), x


def four(s):
    """T1-T1, FLAIR-FLAIR, T1-FLAIR, FLAIR-T1 for the 120 pairs."""
    i, j = E.combos(G, 2).T
    return np.array([s[i, j], s[G + i, G + j], s[i, G + j], s[G + i, j]])


def two(v):
    """The geometric means: within one scan, across the two."""
    v = np.maximum(v, 0)
    return np.sqrt(v[0] * v[1]), np.sqrt(v[2] * v[3])


def cauchy(p, q):
    """Two p values joined (Cauchy combination: valid also when they depend on each other)."""
    p, q = (np.clip(x, 1e-300, 1 - 1e-12) for x in (p, q))
    t = (1 / np.tan(np.pi * p) + 1 / np.tan(np.pi * q)) / 2
    return np.where(t > 0, np.arctan2(1, t) / np.pi, .5 - np.arctan(t) / np.pi)


def one_scan(x, base, deep=None):
    """x: 2 scans x 16 parcels x people x K_SCAN. Strengths beside age and sex only, and beside both scans of the 14 other parcels too. deep: also the largest joined p over all sets of up to `deep` other parcels (both their scans)."""
    k = K_SCAN
    v, taken = E.clean(np.concatenate(list(np.concatenate(list(x), 0)), 1), base)
    c, free = v.T @ v, len(v) - taken
    alone = four(strength(c, free)[0])
    inv, beside = np.linalg.inv(c), np.zeros((4, 120))
    full = free - 2 * k * (G - 2)
    for q, (i, j) in enumerate(E.combos(G, 2)):
        at = np.concatenate([np.arange(b * k, b * k + k) for b in (i, G + i, j, G + j)])
        m = np.linalg.inv(inv[np.ix_(at, at)]).reshape(4, k, 4, k).swapaxes(1, 2)
        w = np.linalg.inv(np.linalg.cholesky(m[range(4), range(4)]))
        for z, (s, t) in enumerate(((0, 2), (1, 3), (0, 3), (1, 2))):
            u = ((w[s] @ m[s, t] @ w[t].T) ** 2).sum() / k
            beside[z, q] = (u - k / full) / (1 - k / full)
    if deep is None:
        return alone, beside, None
    worst, ends = np.zeros((2, 120)), E.combos(G, 2)
    for size in range(deep + 1):
        for s in E.combos(G, size):
            cols = np.array([c for g in s for b in (g, G + g) for c in range(b * k, b * k + k)], int)
            r = c - c[:, cols] @ np.linalg.solve(c[np.ix_(cols, cols)], c[cols]) if len(cols) else c
            rest = [b for b in range(G) if b not in s]
            r = r.copy()
            r[cols, cols] = 1  # the parcels adjusted for: not read below
            x_ = strength(r, free)[1]
            d = np.zeros((2 * G, 2 * G))
            on = np.array([i in rest and j in rest for i, j in ends])
            i, j = ends[on].T
            for a_, b_ in ((i, j), (G + i, G + j), (i, G + j), (G + i, j)):
                y = x_[a_, b_]
                d[a_, b_] = np.linalg.slogdet(np.eye(k) - y @ y.swapaxes(1, 2))[1]
            p = B.p_of(np.array([d[i, j], d[G + i, G + j], d[i, G + j], d[G + i, j]]), k, k, free - len(cols))
            worst[0, on] = np.maximum(worst[0, on], cauchy(p[0], p[1]))
            worst[1, on] = np.maximum(worst[1, on], cauchy(p[2], p[3]))
    return alone, beside, worst


def summary(alone, beside):
    """Mean strength within one scan and across, and the one-scan part: the share of the within-scan strength that the across-scan strength does not reach. Beside age and sex; then beside the other parcels too."""
    out = []
    for v in (alone, beside):
        w, x = (q.mean() for q in two(v))
        out += [w, x, w - x, 1 - x / w if w > 0 else np.nan]
    return np.array(out)


SAYS = [f"{q}, {b}" for b in ("age and sex beside", "the other 14 parcels beside too") for q in ("within one scan", "across the scans", "within minus across", "one-scan part")]


def style_people(which):
    d = D.d
    use = np.flatnonzero(d.held)
    base = np.column_stack([base_of(use, "site" in which), *age_sex(use)])
    return use, base


def style_one(name, which, first, last):
    use, base = style_people(which)
    x = D.code[name][f"main|{K_SCAN}"][:, :, use]
    if first < 0:
        return one_scan(x, base, 3)
    out = []
    for i in range(first, last):
        w = np.sort(np.random.default_rng([446, 5, i]).permutation(len(use))[: round(B.PART * len(use))])
        out.append(summary(*one_scan(x[:, :, w], base[w])[:2]))
    return np.array(out)


def world_one(kind, i):
    """Made-up parcels: 16 with an anatomy that neighbours share. 'same': both scans read it equally well; 'uneven': T1 reads it better than FLAIR, some parcels in one scan only half as well; 'error': as uneven, and each scan has its own error seen in all parcels."""
    r, n, k = np.random.default_rng([446, 6, i]), len(np.flatnonzero(D.d.held)), K_SCAN
    common = r.standard_normal((n, 6))
    x = np.zeros((2, G, n, k))
    share = [np.ones(G), np.ones(G)] if kind == "same" else [r.uniform(.5, 1, G), r.uniform(.25, .8, G)]
    err = [r.standard_normal((n, 3)) for _ in range(2)]
    for g in range(G):
        s = common @ r.standard_normal((6, k)) / 6**.5 * .8 + r.standard_normal((n, k)) * .6
        for v in range(2):
            y = s @ np.linalg.qr(r.standard_normal((k, k)))[0]
            x[v, g] = np.sqrt(share[v][g]) * y + np.sqrt(1.25 - share[v][g]) * r.standard_normal((n, k)) + (.5 * err[v] @ r.standard_normal((3, k)) / 3**.5 if kind == "error" else 0)
    a, b, _ = one_scan(x, np.ones((n, 1)))
    return summary(a, b)


def style(a):
    step = 25
    jobs = [("style_one", n, w, -1, 0) for n in FILES for w in STYLE] + [("style_one", n, w, i, min(i + step, SUBSETS)) for n in FILES for w in STYLE for i in range(0, SUBSETS, step)]
    jobs += [("world_one", kind, i) for kind in ("same", "uneven", "error") for i in range(WORLDS)]
    got = {}
    for j, r in zip(jobs, go(jobs, a.jobs)):
        got.setdefault((j[1], j[2], j[3] < 0) if j[0] == "style_one" else j[1], []).append(r)
    out = {"made-up scans": {k: {s: [round(float(v), 4) for v in (np.mean(got[k], 0)[i], np.std(got[k], 0)[i])] for i, s in enumerate(SAYS)} for k in ("same", "uneven", "error")}, "real": {}}
    draws = {}
    for w in STYLE:
        use, base = style_people(w)
        r = out["real"][w] = {"people": len(use), "columns always adjusted for": int(base.shape[1]), "codes": {}, "gaps": {}}
        for n in FILES:
            alone, beside, worst = got[n, w, True][0]
            point, reps = summary(alone, beside), np.concatenate(got[n, w, False])
            draws[n] = np.vstack([point, reps])
            linked = worst < E.ALPHA
            sd = 2 * reps.std(0, ddof=1)
            r["codes"][n] = {"strengths": {s: {"value": round(float(point[i]), 4), "low": round(float(point[i] - 1.96 * sd[i]), 4), "high": round(float(point[i] + 1.96 * sd[i]), 4)} for i, s in enumerate(SAYS)},
                             "pairs linked": {"within one scan": int(linked[0].sum()), "across the scans": int(linked[1].sum()), "in both ways": int(linked.all(0).sum()), "only within one scan": int((linked[0] & ~linked[1]).sum()), "only across": int((linked[1] & ~linked[0]).sum())},
                             "pairs": {"within, age and sex beside": fine(two(alone)[0]), "across, age and sex beside": fine(two(alone)[1]), "within, other parcels beside": fine(two(beside)[0]), "across, other parcels beside": fine(two(beside)[1]), "linked within": linked[0].astype(int).tolist(), "linked across": linked[1].astype(int).tolist(),
                                       "T1-T1, FLAIR-FLAIR, T1-FLAIR, FLAIR-T1, age and sex beside": fine(alone)}}
        mean = np.mean([draws[n] for n in MODELS["contrastive"]], 0)
        for title, x in (("contrastive_42 - autoencoder_42", draws["contrastive_42"]), ("contrastive_1 - autoencoder_42", draws["contrastive_1"]), ("contrastive_2 - autoencoder_42", draws["contrastive_2"]), ("contrastive, mean of 3 - autoencoder_42", mean), ("untrained_42 - autoencoder_42", draws["untrained_42"])):
            r["gaps"][title] = {}
            for i, s in enumerate(SAYS):
                g = B.gap_of(x[None, :, i], draws["autoencoder_42"][None, :, i], 2.0)
                r["gaps"][title][s] = {q: round(float(g[q]), 4) for q in ("gap", "low", "high")}
            r["gaps"][title]["word"] = B.say(r["gaps"][title][SAYS[3]], .05)
    out["pairs, in order"], out["sets of up to"] = E.combos(G, 2).tolist(), 3
    B.write(a.o / "style.json", out)
    print("STYLE", len(jobs), flush=True)


def result(a):
    out = {n: json.loads((a.o / f"{n}.json").read_text()) for n in ("record", "patterns", "choice", "known", "pairs", "places", "arrows", "readings", "real", "style", "second")}
    s, kn = out["style"]["made-up scans"], out["known"]
    g = out["gates"] = {
        "false links of markers without a cause, largest": max(v["no cause"]["false links per link"] for v in kn.values()), "a shuffled parcel's links, largest": max(float(np.mean([v["parcel shuffled"]["linked after PC"] for q, v in kn.items() if q.split("/")[1] == e])) for e in {q.split("/")[1] for q in kn}),
        "all parcels shuffled, links to the other nodes": out["real"]["shuffled"], "two markers without a link, largest and smallest rate": [f(v["true link 0"] for v in out["pairs"]["found at .05"].values()) for f in (max, min)],
        "one-scan part where nothing but anatomy is shared": [s["same"][SAYS[3]][0], s["uneven"][SAYS[3]][0]], "where each scan has its own error": s["error"][SAYS[3]][0], "second look": out["second"]["ok"]}
    g["graphs may be read"] = bool(max(g["false links of markers without a cause, largest"], g["a shuffled parcel's links, largest"], g["two markers without a link, largest and smallest rate"][0], *g["all parcels shuffled, links to the other nodes"].values()) <= .07 and g["second look"])
    g["style test may be read"] = bool(max(map(abs, g["one-scan part where nothing but anatomy is shared"])) <= .03 and g["where each scan has its own error"] >= .05 and g["second look"])
    B.write(a.o / "result.json", out)
    print("RESULT", json.dumps(g), flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("do", choices=["blocks", "choose", "known", "pairs", "places", "arrows", "readings", "style", "real", "result"])
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.code, t = Path(__file__).resolve().parents[1], time.time()
    if a.do != "blocks":
        load(a)
    globals()[a.do](a)
    print(a.do, round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
