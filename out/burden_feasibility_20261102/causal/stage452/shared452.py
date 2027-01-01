"""Stage 452 (rules: RULES.md): parcels that show the same thing. Three ways to correct for it, tried on made-up markers with a known answer, then the real graphs. Saved codes, processor only.

  python shared452.py blocks|today|choose|known|codes|real|again|result O --adni A [--jobs J]

Ways: today (stage 446's 16 parcels); shared (one node W for what all parcels show, and each parcel's own part); shared pairs (W and the own parts of left-right pairs); tree (whole brain, then areas, then parcels); group (stage 361's group rule).
O/local keeps one row a person and stays on the cluster; the json files hold group numbers only.
"""
import argparse
import json
import os
import time
from pathlib import Path

import brain434 as B
import engine446 as E
import group_regions as M
import numpy as np
import parcels446 as P

G, WIDTH = P.G, P.WIDTH
NETS = ("contrastive_42", "contrastive_1", "contrastive_2", "autoencoder_42")
MODEL = {"contrastive": NETS[:3], "autoencoder": NETS[3:]}
VIEWS, WHO = ("T1", "FLAIR", "average"), ("unseen", "everyone")
WS, OWN, LEVELS, DEEP = (2, 5, 10), (3,), (.05, .02, .01), 2
SHARES, SMALL = (.16, .30), 4
PILOT, ROUNDS, PICKED, NOISE, REPEATS = (int(v) for v in os.environ.get("S452_SIZES", "10,40,24,40,100").split(","))
WAYS = {"today": "the 16 parcels as they are", "shared": "one shared node and 16 own parts", "shared pairs": "one shared node and own parts of left-right pairs", "tree": "from large to small", "group": "stage 361's group rule"}
WHOLE = {"total grey matter": ["ST154SV"], "grey and white matter": ["ST154SV", "ST152SV"], "both lateral ventricles": ["ST37SV", "ST96SV"], "mean thickness": "TA"}
D = P.D


def go(jobs, n):
    return P.go_with(call, jobs, n)


def call(job):
    return globals()[job[0]](*job[1:])


def pairs_of():
    """Left-right pairs: two parcels that each cover the other's mirror image most. The rest stay alone."""
    with np.load(Path(__file__).resolve().parents[1] / "stage330/maps330.npz") as d:
        big = d["GEO16"].astype(int)
    x, y, flip = big.ravel(), big[::-1].ravel(), np.zeros((G, G))
    on = (x >= 0) & (y >= 0)
    np.add.at(flip, (x[on], y[on]), 1)
    best = flip.argmax(1)
    return sorted({tuple(sorted({g, int(best[g])})) if best[best[g]] == g else (g,) for g in range(G)})


# --- the shared node and the own parts ---------------------------------------------------------------------------------------


def shared_part(x, train, w):
    """x: 2 scans x people x 512. The w main patterns of all parcels together (each parcel counts the same), a pair a scan; and what is left of every number once its scan's w patterns are taken out (weights from training people)."""
    z = [P.scaled(v, train) for v in x]
    if any(v.shape[1] != G * WIDTH for v in z):
        raise SystemExit("a number of a code never changes")
    W, left = P.paired(*(P.main_patterns(v, train, w) for v in z), train, w), []
    for v, s in zip(z, W):
        q = np.column_stack([np.ones(len(s)), s])
        left.append(v - q @ np.linalg.lstsq(q[train], v[train], rcond=None)[0])
    return np.array(W), left, z


def block_one(a, name):
    with np.load(a.adni / P.FILES[name]) as f:
        x = np.concatenate([f[f"code_{t}"] for t in ("train", "val", "test")], 1).astype(np.float64)
        train = np.arange(len(f["ids_train"]))
    rows, out, note = D.d.rows, {}, {}
    new = rows[D.d.held]
    if np.isin(new, train).any():
        raise SystemExit("an unseen person was trained on")
    cols = lambda gs: np.concatenate([np.arange(g * WIDTH, (g + 1) * WIDTH) for g in gs])  # noqa: E731
    for w in WS:
        W, left, z = shared_part(x, train, w)
        out[f"W|{w}"] = W[:, rows]
        for k in (*OWN, P.K_SCAN):
            for kind, parts in (("own", [(g,) for g in range(G)]), ("pairs", pairs_of())):
                own = np.array([P.paired(*(P.main_patterns(v[:, cols(gs)], train, k) for v in left), train, k) for gs in parts])  # parts x 2 x people x k
                out[f"{kind}|{w}|{k}"] = own.swapaxes(0, 1)[:, :, rows]
        note[w] = {"share of the code's spread in the shared patterns, unseen people (T1, FLAIR)": P.fine([1 - (e[new] ** 2).sum() / (v[new] ** 2).sum() for e, v in zip(left, z)]),
                   "agreement of T1 and FLAIR, by shared pattern, unseen people": P.fine(P.agreement(W[0][new], W[1][new])),
                   "agreement of the own parts, mean": P.fine(np.mean([P.agreement(p[0][new], p[1][new]).mean() for p in out_parts(left, train, cols)]))}
    B.put(a.o / f"local/{name}.npz", **out)
    return name, note


def out_parts(left, train, cols):
    return [P.paired(*(P.main_patterns(v[:, cols([g])], train, 3) for v in left), train, 3) for g in range(G)]


def tree_of(name):
    """Areas from large to small: average linkage of the parcels by how alike they are in training people (both scans' mean strength). No measure is used."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    use = np.flatnonzero(~D.d.held)
    base = np.column_stack([np.ones(len(use)), B.ages(D.d, use)])
    s = P.one_scan(D.code[name][f"main|{P.K_SCAN}"][:, :, use], base)[0].mean(0)
    far = np.zeros((G, G))
    i, j = E.combos(G, 2).T
    far[i, j] = far[j, i] = 1 - np.clip(s, 0, 1)
    sets = [(g,) for g in range(G)]
    kids = {}
    for u, v in linkage(squareform(far), "average")[:, :2].astype(int):
        sets.append(tuple(sorted(sets[u] + sets[v])))
        kids[sets[-1]] = (sets[u], sets[v])
    return kids


def blocks(a):
    P.K_SCAN = 4
    note = dict(go([("block_one", a, n) for n in NETS], a.jobs))
    B.write(a.o / "blocks.json", {"left-right pairs": [list(p) for p in pairs_of()], "networks": note, "trees": {n: [[list(k), [list(v[0]), list(v[1])]] for k, v in tree_of(n).items()] for n in NETS}})
    print("BLOCKS", len(note), flush=True)


def ready(a):
    a.code = Path(__file__).resolve().parents[1]
    b = argparse.Namespace(o=a.adni / "stage446", adni=a.adni, code=a.code)
    P.load(b)
    D.today, D.own, D.trees = dict(D.pick), {}, {}
    for n in NETS:
        if (a.o / f"local/{n}.npz").exists():
            D.own[n] = B.take(a.o / f"local/{n}.npz")
    if (a.o / "blocks.json").exists():
        D.trees = {n: {tuple(k): (tuple(v[0]), tuple(v[1])) for k, v in t} for n, t in json.loads((a.o / "blocks.json").read_text())["trees"].items()}
    if (a.o / "choice.json").exists():
        D.choice = json.loads((a.o / "choice.json").read_text())["chosen"]
    names = [c["name"] for c in json.loads((a.code / "stage371/measures371.json").read_text())["measures"]]
    D.whole = {k: [i for i, n in enumerate(names) if (n.endswith("TA") if v == "TA" else n in v)] for k, v in WHOLE.items()}
    if any(len(v) != (len(WHOLE[k]) if WHOLE[k] != "TA" else 68) for k, v in D.whole.items()):
        raise SystemExit("a whole-brain measure is missing")


# --- the ways: each gives, for each marker, the groups of parcels it names, and whether W --------------------------------------


def seen(x, view, use):
    """x: 2 scans x ... x people x numbers."""
    x = x[..., use, :]
    return x[0] if view == "T1" else x[1] if view == "FLAIR" else x[0] + x[1]


def nodes_of(name, view, use, way, w=0, k=0):
    """The brain nodes, and which parcels each stands for (none: W)."""
    if way == "today":
        return P.parcels(f"{name}/{view}", use, D.today["cut"]), [(g,) for g in range(G)]
    d = D.own[name]
    kind, parts = ("own", [(g,) for g in range(G)]) if way == "shared" else ("pairs", pairs_of())
    return [seen(d[f"W|{w}"], view, use), *seen(d[f"{kind}|{w}|{k}"], view, use)], [(), *parts]


def by_pc(name, view, use, base, more, made, way, levels, w=0, k=0):
    """{level: markers x brain nodes}, and the nodes' parcels."""
    nodes, parts = nodes_of(name, view, use, way, w, k)
    m, out = len(nodes), {q: [] for q in levels}
    for t in P.graph_of(nodes, more, base, DEEP if way != "today" else D.today["deep"], made):
        for q in levels:
            out[q].append(E.pc(t, roots=(m, m + 1), alpha=q)[0][-1][-1, :m])
    return {q: np.array(v) for q, v in out.items()}, parts


def ratio_tail(s, w, n):
    """P(sum of w z^2 > s x sum of all n z^2), z normal: that is P(sum of (w - s) z^2 - s x (the other n - len(w)) > 0), by a saddlepoint (Kuonen 1999). Exact to a few percent also with few people."""
    m = n - len(w)
    a = np.r_[w - s, -s]
    many = np.r_[np.ones(len(w)), m]
    top, low = a.max(), a.min()
    if top <= 0:
        return 0.0
    if low >= 0:
        return 1.0
    slope = lambda t: (many * a / (1 - 2 * a * t)).sum()  # noqa: E731
    lo, hi = 1 / (2 * low), 1 / (2 * top)
    t = M.brentq(slope, lo * (1 - 1e-10), hi * (1 - 1e-10), xtol=1e-15, rtol=1e-13)
    if abs(t) < 1e-6 * (hi - lo):
        t = 1e-6 * (hi - lo)  # the formula has a hole at the mean
    size = 0.5 * (many * np.log(1 - 2 * a * t)).sum()
    u = np.sign(t) * np.sqrt(max(2 * size, 0))
    v = t * np.sqrt(2 * (many * a * a / (1 - 2 * a * t) ** 2).sum())
    return float(np.clip(M.norm.sf(u + np.log(v / u) / u), 0, 1))


def tree_p(X, y, free, inside):
    """Do the parcels `inside` say more about y than all others do? A global test (numbers that vary more count more), for every y. X: people x (16 k), clean of what is always adjusted for; y the same."""
    k = X.shape[1] // G
    at = np.concatenate([np.arange(g * k, (g + 1) * k) for g in inside])
    rest = np.setdiff1d(np.arange(X.shape[1]), at)
    x, r = X[:, at], y
    if len(rest):
        q = np.linalg.qr(X[:, rest])[0]
        x, r = x - q @ (q.T @ x), y - q @ (q.T @ y)
    w = np.linalg.eigvalsh(x.T @ x)
    w = w[w > 1e-10 * w[-1]]
    return np.array([ratio_tail(s, w, free - len(rest)) for s in ((x.T @ r) ** 2).sum(0) / (r**2).sum(0)])


def by_tree(name, view, use, base, more, made, levels):
    """From large to small (Meinshausen 2008): the whole brain, then the two halves of every area that passed; p x 16 / size of the area. The smallest areas that pass are named."""
    x = np.column_stack(list(seen(D.code[name]["main|3"], view, use)))
    b = np.column_stack([base, *more])
    X, taken = E.clean(x, b)
    y = E.clean(made, b)[0]
    free, kids, known = len(X) - taken, D.trees[name], {}
    top, out = tuple(range(G)), {q: [[] for _ in range(y.shape[1])] for q in levels}
    p = {top: tree_p(X, y, free, top)}
    todo = [top]
    while todo:
        s = todo.pop()
        for c in kids.get(s, ()):
            on = np.flatnonzero(p[s] < max(levels))
            p[c] = np.ones(y.shape[1])
            if len(on):
                p[c][on] = np.maximum(p[s][on], np.minimum(1, tree_p(X, y[:, on], free, c) * G / len(c)))
                todo.append(c)
    for q in levels:
        for s, v in p.items():
            for j in np.flatnonzero(v < q):
                if not any(p[c][j] < q for c in kids.get(s, ()) if c in p):
                    out[q][j].append(s)
    return out


def by_group(name, view, use, base, more, made, levels):
    x = np.column_stack(list(seen(D.code[name]["main|3"], view, use)))
    z, out = np.column_stack([base[:, 1:], *more]), {}
    for q in levels:
        named = M.name_groups([x], made, z, k=3, alpha=q, test="sensitive")[0]
        out[q] = [[tuple(np.flatnonzero(v).tolist())] if v.any() else [] for v in named]
    return out


def judge(groups, right, wrong):
    """groups: the named groups of parcels, () for W. Found; a small group that holds a right parcel; a small group of wrong parcels only; W or an area of more than SMALL parcels."""
    small = [s for s in groups if 0 < len(s) <= SMALL]
    return [bool(groups), any(right[list(s)].any() for s in small), any(wrong[list(s)].all() for s in small), len(small) < len(groups)]


def named(way, name, view, use, base, more, made, levels, w=0, k=0):
    if way == "tree":
        return by_tree(name, view, use, base, more, made, levels)
    if way == "group":
        return by_group(name, view, use, base, more, made, levels)
    got, parts = by_pc(name, view, use, base, more, made, way, levels, w, k)
    return {q: [[parts[i] for i in np.flatnonzero(row)] for row in v] for q, v in got.items()}


# --- made-up markers -------------------------------------------------------------------------------------------------------------


def drawn(who, i, key):
    """People, and markers: (strength, half of the noise, cause) and markers without a cause. Causes: PICKED of the measures and lobes with a known place, then the four whole-brain measures."""
    r = np.random.default_rng([452, key, who == "unseen", i])
    use = np.sort(r.permutation(D.known[who])[: D.size[who]])
    base, more = P.base_of(use), P.age_sex(use)
    y = B.drivers(D.d, use, D.column)
    y = [y, *(y[:, js].sum(1) for js in D.lobes.values())]
    y += [B.drivers(D.d, use, v).sum(1) for v in D.whole.values()]
    y = E.clean(np.column_stack(y), np.column_stack([base, *more]))[0] * np.sqrt(len(use))
    n = y.shape[1] - len(D.whole)
    pick = np.r_[np.sort(r.permutation(n)[:PICKED]), np.arange(n, n + len(D.whole))]
    made = [np.sqrt(h) * y[:, pick] + np.sqrt(1 - h) * P.noise(r, use, len(pick)) for h in SHARES for _ in (0, 1)]
    return use, base, more, pick, np.column_stack([*made, P.noise(r, use, NOISE)])


def truth(pick):
    n = len(D.right)
    none = np.zeros(G, bool)
    return [(D.right[j], D.wrong[j]) if j < n else (none, ~none) for j in pick]


def round_one(name, view, who, i, key, plans):
    """plans: (way, levels, w, k). For each plan and level: (strength, half, cause, 4 answers) and the share of markers without a cause that are linked."""
    use, base, more, pick, made = drawn(who, i, key)
    t, out = truth(pick), {}
    for way, levels, w, k in plans:
        for q, v in named(way, name, view, use, base, more, made, levels, w, k).items():
            n = len(SHARES) * 2 * len(pick)
            x = np.array([judge(s, *t[j % len(pick)]) for j, s in enumerate(v[:n])]).reshape(len(SHARES), 2, len(pick), 4)
            out[way, w, k, q] = x, float(np.mean([bool(s) for s in v[n:]]))
    return pick, out


def today(a):
    """Stage 446's own numbers again, by its own program: the made-up markers of one network."""
    old = json.loads((a.adni / "stage446/known.json").read_text())["contrastive_42/T1|unseen"]
    got = P.go([("known_one", "contrastive_42/T1", "unseen", i, D.today["cut"], P.HELD, 1) for i in range(P.KNOWN)], a.jobs)
    x = P.tell(got, P.HELD)[P.DEEPS.index(D.today["deep"])]
    far = max(abs(x["share held"][h]["measures"][w] - old["share held"][h]["measures"][w]) for h in old["share held"] for w in old["share held"][h]["measures"])
    B.write(a.o / "today.json", {"largest difference to stage 446": far, "ok": far < 1e-9})
    print("TODAY", far, flush=True)


def choose(a):
    """The numbers of patterns and the level for each way and set, on a separate draw: among settings with no more false links than today's, the one with the fewest markers without a link (.16; the two kinds of cause alike); within .01 the fewest numbers, then the stricter level."""
    plans = [("today", (E.ALPHA,), 0, 0), *((way, LEVELS, w, k) for way in ("shared", "shared pairs") for w in WS for k in OWN), ("tree", LEVELS, 0, 0), ("group", LEVELS, 0, 0)]
    jobs = [("round_one", n, v, who, i, 7, [p]) for who in WHO for n in ("contrastive_42", "autoencoder_42") for v in VIEWS for p in plans for i in range(PILOT)]
    rows, chosen = {}, {}
    for j, (pick, out) in zip(jobs, go(jobs, a.jobs)):
        place = pick < len(D.right)
        for q, (x, none) in out.items():
            rows.setdefault((j[3], *q), []).append([np.mean([1 - x[0][:, s, 0].mean() for s in (place, ~place)]), none])
    rows = {q: np.mean(v, 0) for q, v in rows.items()}
    for who in WHO:
        limit = rows[who, "today", 0, 0, E.ALPHA][1]
        chosen[who] = {"today": {"level": E.ALPHA, "w": 0, "k": 0}}
        for way in list(WAYS)[1:]:
            mine = {q[2:]: v for q, v in rows.items() if q[:2] == (who, way)}
            fair = {q: v for q, v in mine.items() if v[1] <= limit} or {q: v for q, v in mine.items() if q[2] == min(LEVELS)}
            best = min(v[0] for v in fair.values())
            w, k, level = min(q for q, v in fair.items() if v[0] <= best + .01)
            chosen[who][way] = {"level": level, "w": w, "k": k}
    B.write(a.o / "choice.json", {"chosen": chosen, "scores: markers without a link, false links": {"|".join(map(str, q)): P.fine(v) for q, v in rows.items()}})
    print("CHOICE", json.dumps(chosen), flush=True)


SAYS = ("no link", "right place", "wrong place", "whole brain or a large area")


def known(a):
    plans = {who: [(way, (c["level"],), c["w"], c["k"]) for way, c in D.choice[who].items()] for who in WHO}
    jobs = [("round_one", n, v, who, i, 1, plans[who]) for who in WHO for n in NETS for v in VIEWS for i in range(ROUNDS)]
    X, F = {}, {}
    for (_, n, v, who, i, *_), (pick, out) in zip(jobs, go(jobs, a.jobs)):
        for (way, *_), (x, none) in out.items():
            x = np.concatenate([~x[..., :1], x[..., 1:]], -1).astype(float)
            X.setdefault((who, way, n, v), []).append(x)
            F.setdefault((who, way, n, v), []).append(none)
            X["pick", who, i] = pick
    out = {"people": {w: [D.size[w], len(D.known[w])] for w in WHO}, "rounds": ROUNDS, "table": {}, "gaps": {}, "words": {}}
    X_, wide = {}, len(D.right) + len(D.whole)
    for q, v in X.items():
        if q[0] != "pick":
            X_[q] = np.array(v)  # rounds x strengths x halves x causes x answers
    views = {"one scan": ("T1", "FLAIR"), "average": ("average",)}

    def family(z, f):
        s = slice(0, PICKED) if f == "place" else slice(PICKED, None)
        return z[:, :, :, s].mean(3) if f != "both" else (z[:, :, :, :PICKED].mean(3) + z[:, :, :, PICKED:].mean(3)) / 2

    def by_measure(who, z):
        """Spread between measures of the known-place kind: each measure's mean over the rounds that drew it; and of the whole-brain ones."""
        s, c = np.zeros(wide), np.zeros(wide)
        for i in range(ROUNDS):
            p = X["pick", who, i]
            s[p] += z[i]
            c[p] += 1
        m, at = s / np.maximum(c, 1), np.flatnonzero(c)
        one, two = at[at < len(D.right)], at[at >= len(D.right)]
        return m[one].var(ddof=1) / len(one), m[two].var(ddof=1) / len(two)

    for who in WHO:
        n, pool = D.size[who], len(D.known[who])
        factor = np.sqrt(n / (pool - n))
        for model, nets in MODEL.items():
            for view, vs in views.items():
                for h, share in enumerate(SHARES):
                    for way in WAYS:
                        z = {m: np.mean([X_[who, way, m, v] for v in vs], 0) for m in nets}
                        out["table"].setdefault(f"{who}|{model}|{view}|{share}", {})[way] = {
                            f: dict(zip(SAYS, P.fine(np.mean([family(z[m], f)[:, h].mean((0, 1)) for m in nets], 0)))) for f in ("place", "whole", "both")
                        } | {"false links": P.fine(np.mean([F[who, way, m, v] for m in nets for v in vs]))}
                        if way == "today":
                            old = z
                            continue
                        r = out["gaps"].setdefault(f"{who}|{model}|{view}|{share}", {})[way] = {}
                        for f in ("place", "whole", "both"):
                            for j, say in enumerate(SAYS):
                                g = np.array([(family(z[m], f) - family(old[m], f))[:, h, :, j] for m in nets]).swapaxes(0, 1)  # rounds x copies x halves
                                q = B.gap_known(g, factor)
                                one, two = by_measure(who, np.mean([(z[m] - old[m])[:, h, :, :, j].mean(1) for m in nets], 0))
                                more = {"place": one, "whole": two, "both": (one + two) / 4}[f]
                                se = np.hypot((q["high"] - q["low"]) / 3.92, np.sqrt(more))
                                r[f"{f}: {say}"] = {"gap": P.fine(q["gap"]), "low": P.fine(q["gap"] - 1.96 * se), "high": P.fine(q["gap"] + 1.96 * se)}
                        t = out["table"][f"{who}|{model}|{view}|{share}"]
                        fair = t[way]["false links"] <= t["today"]["false links"] + .01
                        no, wrong, right = r["both: no link"], r["place: wrong place"], r["place: right place"]
                        calm = wrong["gap"] <= .01
                        r["words"] = ["CORRECTS FOR IT" if fair and calm and no["gap"] <= -.10 and no["high"] < 0 else "MORE FALSE LINKS, NOT COMPARED" if not fair else "NOT SHOWN",
                                      "FINDS THE PLACE BETTER" if fair and calm and right["gap"] >= .10 and right["low"] > 0 else "MORE FALSE LINKS, NOT COMPARED" if not fair else "NOT SHOWN"]
    out["words"] = {f"{who}, {view}: {way}": out["gaps"][f"{who}|contrastive|{view}|{SHARES[0]}"][way]["words"] for who in WHO for view in views for way in list(WAYS)[1:]}
    B.write(a.o / "known.json", out)
    print("KNOWN", json.dumps(out["words"]), flush=True)


# --- the shared part and the scans; the real graphs --------------------------------------------------------------------------------


def codes_one(name, which, w, i):
    """Stage 446's one-scan part: of the parcels as they are, with W adjusted for, and of the own parts."""
    use, base = P.style_people(which)
    if i:
        use = np.sort(np.random.default_rng([452, 5, i]).permutation(len(use))[: round(B.PART * len(use))])
        full, b = P.style_people(which)
        use, base = full[use], b[use]
    P.K_SCAN = 4
    x, W = D.code[name]["main|4"][:, :, use], D.own[name][f"W|{w}"][:, use]
    own = D.own[name][f"own|{w}|4"][:, :, use]
    out = []
    for q, b in ((x, base), (x, np.column_stack([base, *W])), (own, base)):
        v, taken = E.clean(np.concatenate(list(np.concatenate(list(q), 0)), 1), b)
        near, across = (z.mean() for z in P.two(P.four(P.strength(v.T @ v, len(v) - taken)[0])))
        out.append([near, across, near - across, 1 - across / near])
    return np.array(out)


def codes(a):
    out, reps = {}, max(REPEATS // 2, 4)
    for w in WS:
        jobs = [("codes_one", n, P.STYLE[0], w, i) for n in NETS for i in range(reps + 1)]
        got = np.array(go(jobs, a.jobs)).reshape(len(NETS), reps + 1, 3, 4)
        for m, nets in MODEL.items():
            x = got[[NETS.index(n) for n in nets]].mean(0)
            se = 2 * x[1:].std(0, ddof=1)
            out[f"{m}, {w} shared patterns"] = {t: {s: P.fine([x[0, i, j], x[0, i, j] - 1.96 * se[i, j], x[0, i, j] + 1.96 * se[i, j]]) for j, s in enumerate(("within one scan", "across the scans", "within minus across", "one-scan part"))} for i, t in enumerate(("parcels as they are", "parcels, both scans' shared patterns adjusted for", "own parts"))}
    B.write(a.o / "codes.json", out)
    print("CODES", len(out), flush=True)


def real_one(name, view, graph, first, last):
    """Shared node and own parts beside age, sex, APOE4, the markers and cognition. first -1: everybody; else repeats with 80%."""
    use, more, base, _ = P.setting(graph)
    c = D.choice[P.GRAPHS[graph][1]]["shared"]
    nodes = nodes_of(name, view, use, "shared", c["w"], c["k"])[0]
    m, n = len(nodes), len(use)
    fit = lambda s: E.pc(P.graph_of([x[s] for x in nodes], [x[s] for x in more], base[s], DEEP), roots=(m, m + 1, m + 2), sink=m + len(more) - 1, alpha=c["level"])[0][-1]  # noqa: E731
    if first < 0:
        return fit(np.arange(n)).astype(float)
    return sum(fit(np.sort(np.random.default_rng([452, 3, i]).permutation(n)[: round(B.PART * n)])).astype(float) for i in range(first, last))


def real(a):
    step, out = 25, {}
    jobs = [("real_one", n, v, g, *z) for n in NETS for v in VIEWS for g in P.GRAPHS for z in [(-1, 0), *((i, min(i + step, REPEATS)) for i in range(0, REPEATS, step))]]
    got = {}
    for j, x in zip(jobs, go(jobs, a.jobs)):
        got.setdefault((j[1], j[2], j[3], j[4] < 0), []).append(x)
    for g in P.GRAPHS:
        use, _, base, names = P.setting(g)
        r = out[g] = {"people": len(use), "nodes": ["shared", *(f"g{i:02d}" for i in range(G)), *names], "order": "upper triangle, row by row, whole percent", "share": {}, "copies with the link, everybody": {}}
        up = np.triu_indices(1 + G + len(names), 1)
        for m, nets in MODEL.items():
            for v, vs in (("one scan", ("T1", "FLAIR")), ("average", ("average",))):
                r["share"][f"{m}|{v}"] = np.round(100 * np.mean([np.sum(got[n, w, g, False], 0) / REPEATS for n in nets for w in vs], 0)[up]).astype(int).tolist()
                r["copies with the link, everybody"][f"{m}|{v}"] = np.sum([got[n, w, g, True][0] for n in nets for w in vs], 0)[up].astype(int).tolist()
    B.write(a.o / "real.json", out)
    print("REAL", len(jobs), flush=True)


# --- a second look ---------------------------------------------------------------------------------------------------------------


def again(a):
    """The new pieces a second way: W from the people's own products, own parts by normal equations, one network; PC's p of a marker beside W and a parcel by two regressions; the tree's p by exchanging leftovers."""
    name = NETS[0]
    with np.load(a.adni / P.FILES[name]) as f:
        x = np.concatenate([f[f"code_{t}"] for t in ("train", "val", "test")], 1).astype(np.float64)
        train = np.arange(len(f["ids_train"]))
    rows, w, same = D.d.rows, WS[1], []
    q = lambda z: np.linalg.qr(z - z.mean(0))[0]  # noqa: E731
    span = lambda s, t: float(np.linalg.svd(q(s).T @ q(t))[1].min())  # noqa: E731
    for v in (0, 1):
        z = (x[v] - x[v][train].mean(0)) / x[v][train].std(0)
        val, vec = np.linalg.eigh(z[train].T @ z[train])
        s = z @ vec[:, -w:]
        same.append(span(s[rows], D.own[name][f"W|{w}"][v]))
        b = np.linalg.solve(s[train].T @ s[train], s[train].T @ z[train])
        left = z - s @ b
        for g in (0, 7, 15):
            y = left[:, g * WIDTH:(g + 1) * WIDTH]
            y = y / y[train].std(0)
            same.append(span((y @ np.linalg.eigh(y[train].T @ y[train])[1][:, -3:])[rows], D.own[name][f"own|{w}|3"][v, g]))
    use, base, more, _, made = drawn("unseen", 0, 9)
    nodes = nodes_of(name, "average", use, "shared", w, 3)[0]
    far = []
    for j, t in zip(range(6), P.graph_of(nodes, more, base, DEEP, made[:, :6])):
        for g, beside in ((0, ()), (0, (3,)), (5, (0,)), (5, (0, 9))):
            c = np.column_stack([base, *(nodes[i] for i in beside)])
            rss = lambda z: ((made[:, j] - z @ np.linalg.lstsq(z, made[:, j], rcond=None)[0]) ** 2).sum()  # noqa: E731, B023
            full = np.column_stack([c, nodes[g]])
            k, free = nodes[g].shape[1], len(use) - np.linalg.matrix_rank(full)
            p = M.fisher.sf((rss(c) / rss(full) - 1) * free / k, k, free)
            far.append(abs(p - t.p(g, t.m - 1, np.array([sum(1 << i for i in beside)]))[0]))
    b = np.column_stack([base, *more])
    X, taken = E.clean(np.column_stack(list(seen(D.code[name]["main|3"], "average", use))), b)
    r, turn = np.random.default_rng([452, 11]), []
    noise = E.clean(r.standard_normal((len(use), 4000)), b)[0]
    for s in (tuple(range(G)), *D.trees[name][tuple(range(G))], (3,)):
        p = tree_p(X, noise, len(use) - taken, s)
        turn.append([float((p < q).mean()) for q in (.05, .01)])
    ok = min(same) > 1 - 1e-6 and max(far) < 1e-8 and all(abs(u - .05) < .015 and v < .02 for u, v in turn)
    B.write(a.o / "again.json", {"smallest agreement of the patterns' spaces": min(same), "largest difference of p": max(far), "tree's test on noise, below .05 and .01, by area": turn, "ok": bool(ok)})
    print("AGAIN", min(same), max(far), turn, ok, flush=True)


def result(a):
    out = {n: json.loads((a.o / f"{n}.json").read_text()) for n in ("blocks", "today", "choice", "known", "codes", "real", "again")}
    worst = max(v["false links"] for t in out["known"]["table"].values() for v in t.values())
    out["gates"] = {"stage 446 repeats": out["today"]["ok"], "second look": out["again"]["ok"], "false links, largest": worst, "ways and sets with more than .07, not read": sorted({f"{q}|{w}" for q, t in out["known"]["table"].items() for w, v in t.items() if v["false links"] > .07}), "may be read": bool(out["today"]["ok"] and out["again"]["ok"])}
    B.write(a.o / "result.json", out)
    print("RESULT", json.dumps(out["gates"]), flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("do", choices=["blocks", "today", "choose", "known", "codes", "real", "again", "result"])
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=24)
    a = q.parse_args()
    (a.o / "local").mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.do != "result":
        ready(a)
    globals()[a.do](a)
    print(a.do, round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
