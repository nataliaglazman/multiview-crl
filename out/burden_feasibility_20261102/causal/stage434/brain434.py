"""Stage 434 (rules: RULES.md): the whole code as one node of a causal graph with blood markers, PET and cognition. Saved codes only, processor only, nothing is trained.

  python brain434.py people|blocks|pilot|known|repeat325|real|result O --adni A [--jobs J]

Files with one row a person (O/local) stay on the cluster. result.json, result.txt, pilot.json, people.json and record.json hold group numbers only.
"""
import argparse
import itertools
import json
import os
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import f as F_dist
from scipy.stats import ncf, norm, rankdata

SEEDS, N_TRAIN = (42, 1, 2), 1121
two = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{{}}_step20000.npz"
KINDS = {  # letter: (name, file by seed)
    "c": ("contrastive", "stage333/exports/" + two.format("", "aeenc")),
    "e": ("autoencoder", "stage344/exports/" + two.format("", "aerecon")),
    "q": ("contrastive + fine detail", "stage418p/exports/" + two.format("aimlocal418_small256w0_", "aeenc")),
    "r": ("autoencoder + fine detail", "stage418p/exports/" + two.format("aimlocal418_small256w0_", "aerecon")),
    "a": ("contrastive + small matches", "stage420/exports/" + two.format("own256w4_", "aeenc")),
    "b": ("autoencoder + small matches", "stage420/exports/" + two.format("own256share_", "aerecon")),
    "w": ("contrastive + small matches, other scan", "stage415/exports/" + two.format("small256w4_", "aeenc")),
    "u": ("untrained", "stage348/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}_untrained.npz"),
    "p": ("plain image patterns", "stage317/codes/W512_s0.npz"),
}
MAIN, SINGLE = "ceqrabw", ("p", "FreeSurfer")  # one file, no seeds
PAIRS = [("q", "r"), ("a", "b"), ("q", "c"), ("a", "c"), ("r", "e"), ("b", "e"), ("c", "e")]
MARKERS = {"amyloid": "amyloid PET", "ab42_40": "Abeta42/40", "ptau217": "p-tau217", "tau": "tau PET", "nfl": "NfL"}
GRAPHS = {"blood": ("ab42_40", "ptau217", "nfl"), "all": ("ab42_40", "ptau217", "nfl", "amyloid", "tau")}
ROOTS = ("age", "sex", "APOE4")
SEVEN = {"grey matter": "ST154SV", "ventricle": "ST37SV", "lesion load": "ST128SV", "hippocampus": "ST29SV", "entorhinal thickness": "ST24TA", "thalamus": "ST61SV", "frontal area": "ST56SA"}
SETTINGS = ("t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")
ALPHA, SMALLEST, PART, SUBSETS = .05, 8, .8, 400
SHARES, S_LINK, S_CAUSE = (0, .05, .1, .2, .3, .5), .2, (.3, .5)
PILOT_K, OUTER, INNER = (5, 10, 20, 30), 400, 100
LINE_REAL, LINE_KNOWN = .02, .05


def put(path, **arrays):
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **arrays)
    os.replace(new, path)


def take(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def write(path, x):
    new = path.with_name(f".{path.name}.new")
    new.write_text(json.dumps(x, indent=1))
    os.replace(new, path)


def runs(kinds):
    return [n for k in kinds for n in ([k] if k in SINGLE else [f"{k}{s}" for s in SEEDS])]


def normal(v):
    x = norm.ppf((rankdata(v) - .5) / len(v))
    return (x - x.mean()) / x.std()


# --- one test ---------------------------------------------------------------------------------------------------------


def p_of(log, p, q, left):
    """Wilks' lambda (its logarithm) between p columns and q columns with `left` free numbers a column, as an F test (Rao). Exact for normal leftovers when the smaller of p and q is 1 or 2; the only case here."""
    a = p * p + q * q - 5
    t = np.sqrt((p * p * q * q - 4) / a) if a > 0 and p * q > 2 else 1.0
    d1, d2 = p * q, (left - (p + q + 1) / 2) * t - p * q / 2 + 1
    x = np.exp(np.minimum(log, 0) / t)
    return F_dist.sf((1 - x) / x * d2 / d1, d1, d2)


def span(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > 1e-8 * s[0]]


class Tables:
    """All tests of one graph. nodes: list of people x columns (age two columns), the last one cognition; block: people x K numbers, the brain; base: always adjusted for (ones, and labels).
    The brain is node len(nodes). Everything comes from two tables of products: the nodes' leftovers beside the base, and beside the base and the brain."""

    def __init__(s, nodes, block, base):
        q = span(base)
        v, x = (y - q @ (q.T @ y) for y in (np.column_stack(nodes), block))
        v = v / np.linalg.norm(v, axis=0)
        b = span(x)
        s.K, s.free, s.m = b.shape[1], len(v) - q.shape[1], len(nodes)
        s.wide = [n.shape[1] for n in nodes]
        at = np.split(np.arange(sum(s.wide)), np.cumsum(s.wide)[:-1])
        first = v.T @ v
        both = np.stack([first, first - (z := b.T @ v).T @ z])
        s.log, s.cols, groups = np.zeros((2, 1 << s.m)), np.zeros(1 << s.m, int), {}
        for k in range(1, 1 << s.m):
            ix = np.concatenate([at[j] for j in range(s.m) if k >> j & 1])
            s.cols[k] = len(ix)
            groups.setdefault(len(ix), []).append((k, ix))
        for g in groups.values():
            ks, ix = np.array([k for k, _ in g]), np.array([i for _, i in g])
            s.log[:, ks] = np.linalg.slogdet(both[:, ix[:, :, None], ix[:, None, :]])[1]

    def pair(s, a, b, sets, brain):
        """p and what is left (Wilks' lambda) for two nodes beside each of the sets (bits), with (1) or without (0) the brain."""
        sets, i, j, d = np.asarray(sets), 1 << a, 1 << b, s.log[brain]
        log = d[sets | i | j] + d[sets] - d[sets | i] - d[sets | j]
        return p_of(log, s.wide[a], s.wide[b], s.free - s.cols[sets] - brain * s.K), log

    def brain(s, a, sets):
        """The same for a node and the brain."""
        sets, d = np.asarray(sets), s.log
        log = d[1, sets | 1 << a] - d[1, sets] - d[0, sets | 1 << a] + d[0, sets]
        return p_of(log, s.wide[a], s.K, s.free - s.cols[sets]), log

    def share(s, a, given):
        """The share of node a (one column) that the brain explains beside the nodes in `given`, freed of what chance gives."""
        n = s.free - s.cols[given]
        return 1 - np.exp(s.brain(a, [given])[1][0]) * n / (n - s.K)

    def same(s, a, b, given, brain):
        """The squared partial correlation of two nodes (one column each), freed of what chance gives."""
        n = s.free - s.cols[given] - brain * s.K
        return 1 - np.exp(s.pair(a, b, [given], brain)[1][0]) * n / (n - 1)


def supersets(must, may):
    """Every set (bits) that holds `must` and any of `may`."""
    may = [j for j in may if not must >> j & 1]
    return [must | sum(1 << j for j in c) for r in range(len(may) + 1) for c in itertools.combinations(may, r)]


def pc(t, alpha=ALPHA, roots=3):
    """Stable PC. Links among the first `roots` nodes are not asked about; cognition (the last node) is never adjusted for. Returns which pairs stay linked; the brain is node t.m."""
    B, C = t.m, t.m - 1
    near = {i: {j for j in range(B + 1) if j != i} for i in range(B + 1)}
    for size in range(B + 1):
        then, any_left = {i: frozenset(v) for i, v in near.items()}, False
        for i, j in itertools.combinations(range(B + 1), 2):
            if j < roots or j not in then[i]:
                continue
            for side in {then[i] - {j, C}, then[j] - {i, C}}:
                if len(side) < size:
                    continue
                any_left = True
                sets = list(itertools.combinations(sorted(side), size))
                bits = np.array([sum(1 << k for k in c if k != B) for c in sets], int)
                if j == B:
                    p = t.brain(i, bits)[0]
                else:
                    has, p = np.array([B in c for c in sets], bool), np.zeros(len(sets))
                    for w in (0, 1):
                        if (has == w).any():
                            p[has == w] = t.pair(i, j, bits[has == w], w)[0]
                if (p > alpha).any():
                    near[i].discard(j), near[j].discard(i)
                    break
        if not any_left:
            break
    return np.array([[j in near[i] for j in range(B + 1)] for i in range(B + 1)])


# --- people and blocks ------------------------------------------------------------------------------------------------


def people(a):
    """Stage 322's 1,129 people with their markers within two years and within one, cognition at the scan, site and scan settings (stage 433's). Counts only are printed."""
    import graph322 as B
    import graph325 as M
    import score232 as S232

    c = {d: M.cohort(a, d) for d in (365, 730)}
    old, at = take(a.adni / "stage433/people.npz"), [list(B.MARKERS).index(m) for m in MARKERS]
    far = c[730]
    if not np.array_equal(old["rows"], far.rows) or not np.allclose(old["z"], far.z[:, :2]) or not np.array_equal(old["held"], ~far.trained):
        raise SystemExit("other people than stage 433's")
    cog = np.full(len(far.rows), np.nan)
    cog[far.tested] = S232.composite(far.today[far.tested], names=list(B.SCORES))[0]
    fs = take(a.adni / "stage384/local/people.npz")
    put(a.o / "local/people.npz", rows=far.rows, z=far.z, held=~far.trained, cognition=cog, near=c[365].markers[:, at], far=far.markers[:, at], fs_rows=fs["rows"], fs_y=fs["y"], **{k: old[k] for k in old if k.startswith("lab_")})
    d = cohort(a.o)
    out = {"people": len(d.rows), "unseen": int(d.held.sum()), "unseen with FreeSurfer": int((d.held & d.fs).sum()), "sets": {n: len(set_of(d, *n.split("|"))) for n in NAMES}}
    write(a.o / "people.json", out)
    print("PEOPLE", json.dumps(out), flush=True)


NAMES = [f"{g}|{who}|{when}" for g in GRAPHS for who in ("unseen", "everyone") for when in ("two", "one")]


def cohort(O):
    d = SimpleNamespace(**take(O / "local/people.npz"))
    d.fs = np.isin(d.rows, d.fs_rows)
    return d


def set_of(d, graph, who, when):
    """Places in the cohort: everyone with cognition and all the graph's markers, within two years of the scan or within one."""
    v = (d.far if when == "two" else d.near)[:, [list(MARKERS).index(m) for m in GRAPHS[graph]]]
    return np.flatnonzero(np.isfinite(v).all(1) & np.isfinite(d.cognition) & (d.held if who == "unseen" else True))


def numbers(a, name):
    """1552 x numbers: both scans side by side."""
    if name == "FreeSurfer":
        d = cohort(a.o)
        x = np.full((1552 if not a.any else int(max(d.rows.max(), d.fs_rows.max())) + 1, d.fs_y.shape[1]), np.nan)
        x[d.fs_rows] = d.fs_y
        return x
    return np.load(a.o / f"local/code_{name}.npy")


def shorten(x, fit, k=max(PILOT_K) * 2):
    """The first k principal components of the numbers, each scaled to size one, fitted on the people `fit` only. No label is used."""
    fit = fit[np.isfinite(x[fit]).all(1)]
    mean, sd = x[fit].mean(0), x[fit].std(0)
    on = sd > 1e-6 * sd.max()
    z = (x[:, on] - mean[on]) / sd[on]
    v = np.linalg.svd(z[fit], full_matrices=False)[2][:k]
    return z @ v.T


def blocks(a):
    """Each code's file checked and laid side by side; its components, fitted without the scored people: 'train' on the training people, for sets of unseen people; 'pilot' on the training people outside the pilot's pool and on nobody else; 'rest_G' on everybody outside graph G's set of everyone."""
    from joblib import Parallel, delayed

    who, record = np.load(a.adni / "stage384/ids.npy").astype(str), {}
    for k, (label, file) in KINDS.items():
        for s in SEEDS if k not in SINGLE else ("",):
            f, n = a.adni / file.format(s), f"{k}{s}"
            with np.load(f) as d:
                x, ids = (np.concatenate([d[f"{w}_{t}"] for t in ("train", "val", "test")], axis=ax) for w, ax in (("code", 1), ("ids", 0)))
            if x.shape != (2, len(who), 512) or not np.isfinite(x).all() or not np.array_equal(ids.astype(str), who):
                raise SystemExit(f"{n}: another size, not finite, other people or another order")
            record[n] = {"what": label, "file": file.format(s), "sha256": sha256(f.read_bytes()).hexdigest()[:12], "people": len(who)}
            np.save(a.o / f"local/code_{n}.npy", np.column_stack([x[0], x[1]]).astype(np.float64))
    write(a.o / "record.json", record)
    Parallel(n_jobs=a.jobs)(delayed(block_one)(a, n) for n in runs([*KINDS, "FreeSurfer"]))
    print("BLOCKS", len(record) + 1, flush=True)


def fits(a, d, total):
    train = np.arange(total) < a.train
    pool = np.zeros(total, bool)
    pool[pilot_pool(d)] = True
    out = {"train": np.flatnonzero(train), "pilot": np.flatnonzero(train & ~pool)}
    for g in GRAPHS:
        scored = np.isin(np.arange(total), d.rows[set_of(d, g, "everyone", "two")])
        out[f"rest_{g}"] = np.flatnonzero(~scored)
    return out


def pilot_pool(d):
    """Training people with FreeSurfer's measures: every second one, so that the others can be fitted on."""
    return d.rows[np.flatnonzero(~d.held & d.fs)][::2]


def block_one(a, name):
    x, d = numbers(a, name), cohort(a.o)
    put(a.o / f"local/block_{name}.npz", **{k: shorten(x, f)[d.rows] for k, f in fits(a, d, len(x)).items()})


def block(a, name, which, k):
    with np.load(a.o / f"local/block_{name}.npz") as d:
        return d[which][:, :k]


# --- where the answer is known ----------------------------------------------------------------------------------------


def drivers(d, use, names):
    """FreeSurfer's measures of the cohort's places `use`, as normal scores."""
    at = np.searchsorted(d.fs_rows, d.rows[use])
    return np.column_stack([normal(d.fs_y[at, j]) for j in names])


def ages(d, use):
    age = (d.z[use, 0] - d.z[use, 0].mean()) / d.z[use, 0].std()
    return np.column_stack([age, age**2 - np.mean(age**2), d.z[use, 1] - d.z[use, 1].mean()])


def unit(x):
    x = x - x.mean(0)
    return x / np.sqrt((x**2).mean(0))


def rates(x, driver, cov, n, key, shares, causes, outer, inner=INNER):
    """How often the test says 'linked' (p below .05), for made-up variables driven by brain measures.
    x: {name: people x K}. Each of `outer` repeats draws n of the people; in it `inner` fresh pairs of made-up variables for each measure. The people and the noise are the same for every code.
    link[share]: a variable that holds this share of the measure, against the brain. false[cause]: two variables that each hold this share of one measure and nothing else in common, against each other beside the brain (the last axis: two halves of the noise, so that the luck of the noise can be told from the luck of the people)."""
    names, total, m = list(x), len(driver), driver.shape[1]
    link, false, left = np.zeros((outer, len(names) + 3, len(shares), m)), np.zeros((outer, len(names) + 3, len(causes), m, 2)), np.zeros((outer, len(names) + 3, m))
    for o in range(outer):
        rng = np.random.default_rng([434, key, o])
        who = rng.permutation(total)[:n]
        base = span(np.column_stack([np.ones(n), cov[who]]))
        clean = lambda v: v - base @ (base.T @ v)  # noqa: E731, B023
        D = unit(driver[who])
        e1, e2 = (unit(rng.standard_normal((n, m * inner))).reshape(n, m, inner) for _ in range(2))
        made = [(np.sqrt(s) * D[:, :, None] + np.sqrt(1 - s) * e1).reshape(n, -1) for s in shares]
        twin = [[(np.sqrt(s) * D[:, :, None] + np.sqrt(1 - s) * e).reshape(n, -1) for e in (e1, e2)] for s in causes]
        made, twin, Dc = [clean(v) for v in made], [[clean(v) for v in t] for t in twin], clean(D)
        free = n - base.shape[1]
        shuffled = x[names[0]][who][rng.permutation(n)]
        for i, b in enumerate([*(x[k][who] for k in names), shuffled, None, "own"]):
            if isinstance(b, str):  # the measure itself is adjusted for
                u = Dc / np.linalg.norm(Dc, axis=0)
                gone = lambda v: (v.reshape(n, m, inner) - u[:, :, None] * np.einsum("ij,ijk->jk", u, v.reshape(n, m, inner))[None]).reshape(n, -1)  # noqa: E731, B023
                k = 1
            elif b is None:
                gone, k = (lambda v: v), 0
            else:
                q = span(clean(b))
                gone, k = (lambda v: v - q @ (q.T @ v)), q.shape[1]  # noqa: B023
                for j, v in enumerate(made):
                    log = np.log((gone(v) ** 2).sum(0) / (v**2).sum(0))
                    link[o, i, j] = (p_of(log, 1, k, free) < ALPHA).reshape(m, inner).mean(1)
                left[o, i] = (gone(Dc) ** 2).sum(0) / (Dc**2).sum(0) * free / (free - k)
            for j, (v, z) in enumerate(twin):
                v, z = gone(v), gone(z)
                r2 = (v * z).sum(0) ** 2 / (v**2).sum(0) / (z**2).sum(0)
                false[o, i, j] = (p_of(np.log1p(-r2), 1, 1, free - k) < ALPHA).reshape(m, 2, inner // 2).mean(2)
    return {"link": link, "false": false, "left": left}


def pilot(a):
    """How many components: on training people and made-up variables only, the two usual networks together (their average is all that is printed)."""
    from joblib import Parallel, delayed

    d = cohort(a.o)
    use = np.flatnonzero(np.isin(d.rows, pilot_pool(d)))
    n, m = min(len(set_of(d, "blood", "unseen", "two")), round(.9 * len(use))), drivers(d, use, seven_at())
    names = runs("ce")
    def one(k):  # noqa: E306
        return rates({x: block(a, x, "pilot", k)[use] for x in names}, m, ages(d, use), n, 1, (S_LINK,), S_CAUSE[:1], 100)
    got, out = Parallel(n_jobs=min(a.jobs, len(PILOT_K)))(delayed(one)(k) for k in PILOT_K), {"people drawn": n, "of": len(use)}
    for k, g in zip(PILOT_K, got):
        link, false, shuffled = float(g["link"][:, : len(names)].mean()), float(g["false"][:, : len(names)].mean()), float(g["false"][:, len(names)].mean())
        # any block costs power and so hides false links too; only what a shuffled block of the same size doesn't take away counts
        out[k] = {"a link of a fifth found": link, "false link left": false, "beside a shuffled block": shuffled, "score": (link + shuffled - false) / 2}
    best = max(out[k]["score"] for k in PILOT_K)
    out["chosen"] = min(k for k in PILOT_K if out[k]["score"] >= best - .01)
    write(a.o / "pilot.json", out)
    print("PILOT", json.dumps(out), flush=True)


def seven_at():
    names = [m["name"] for m in json.loads((Path(__file__).parent / "../stage371/measures371.json").read_text())["measures"]]
    return [names.index(x) for x in SEVEN.values()]


def known(a):
    from joblib import Parallel, delayed

    d, K = cohort(a.o), a.K
    pool = np.flatnonzero(d.held & d.fs)
    names, cov = runs([*KINDS, "FreeSurfer"]), ages(d, pool)
    sizes = {g: len(set_of(d, g, "unseen", "two")) for g in GRAPHS}
    m, every = drivers(d, pool, seven_at()), drivers(d, pool, range(d.fs_y.shape[1]))
    todo = [("main", sizes["blood"], K, m, SHARES, 1), ("all", sizes["all"], K, m, SHARES, 2), ("double", sizes["blood"], 2 * K, m, SHARES, 1), ("measures", sizes["blood"], K, every, (0, S_LINK), 3)]
    cut, out = 20, {}
    def part(name, n, k, driver, shares, key, i):  # noqa: E306
        path = a.o / f"local/known_{name}_{i}.npz"
        if not path.exists():
            n = min(n, round(.9 * len(pool)))
            put(path, n=n, **rates({x: block(a, x, "train", k)[pool] for x in names}, driver, cov, n, 1000 * key + i, shares, S_CAUSE, *((OUTER // cut,) if name != "measures" else (4, 20))))
    Parallel(n_jobs=a.jobs)(delayed(part)(*t, i) for t in todo for i in range(cut))
    for name, n, k, *_ in todo:
        got = [take(a.o / f"local/known_{name}_{i}.npz") for i in range(cut)]
        put(a.o / f"local/known_{name}.npz", n=got[0]["n"], pool=len(pool), **{w: np.concatenate([g[w] for g in got]) for w in ("link", "false", "left")})
    graphs_ = Parallel(n_jobs=a.jobs)(delayed(made_graph)(a, x, K, sizes["blood"]) for x in names)
    put(a.o / "local/known_graph.npz", **dict(zip(names, graphs_)))
    print("KNOWN", len(pool), sizes, flush=True)


TRUE_LINKS = [("A", "brain"), ("C", "brain"), ("cognition", "brain"), ("A", "B"), ("A", "cognition")]
NO_LINKS = [("B", "brain"), ("A", "C"), ("B", "C"), ("B", "cognition"), ("C", "cognition")]
MADE = ("A", "B", "C")


def made_graph(a, name, K, n, outer=200):
    """A whole graph whose links are known: the hippocampus drives A, A drives B, the ventricle drives C, entorhinal thickness and A drive cognition. How often PC links each pair."""
    d = cohort(a.o)
    pool = np.flatnonzero(d.held & d.fs)
    x, m, n = block(a, name, "train", K)[pool], unit(drivers(d, pool, seven_at())), min(n, round(.9 * len(pool)))
    h, v, e = (m[:, list(SEVEN).index(k)] for k in ("hippocampus", "ventricle", "entorhinal thickness"))
    out = np.zeros((outer, 8, 8))
    for o in range(outer):
        rng = np.random.default_rng([434, 7, o])
        who, z = rng.permutation(len(pool))[:n], rng.standard_normal((4, len(pool)))
        A = np.sqrt(.3) * h + np.sqrt(.7) * z[0]
        B, C, cog = np.sqrt(.3) * A + np.sqrt(.7) * z[1], np.sqrt(.3) * v + np.sqrt(.7) * z[2], np.sqrt(.2) * e + np.sqrt(.2) * A + np.sqrt(.6) * z[3]
        cov = ages(d, pool)[who]
        nodes = [cov[:, :2], cov[:, 2:], d.z[pool, 2:3][who] - d.z[pool, 2][who].mean(), *(q[who, None] for q in (A, B, C, cog))]
        out[o] = pc(Tables(nodes, x[who], np.ones((n, 1))))
    return out


# --- the real graphs --------------------------------------------------------------------------------------------------


def labels(d, use):
    """Site and scan settings; classes with fewer than SMALLEST people become 'other'."""
    out = []
    for k in ("site", *SETTINGS):
        v = getattr(d, f"lab_{k}")[use]
        size = np.bincount(v)
        kept = [i for i in np.argsort(-size, kind="stable") if size[i] >= SMALLEST]
        v = np.where(np.isin(v, kept), v, -1)
        if 0 < (v == -1).sum() < SMALLEST and kept:
            v = np.where(v == -1, kept[-1], v)
        out += [(v == i).astype(float) for i in [i for i in [*kept, -1] if (v == i).any()][1:]]
    return np.column_stack(out) if out else np.zeros((len(use), 0))


def table_of(d, graph, use, when):
    """The nodes (age with its square, sex, APOE4, the markers, cognition) and what is always adjusted for."""
    v = (d.far if when == "two" else d.near)[use]
    cov = ages(d, use)
    marks = [normal(v[:, list(MARKERS).index(m)])[:, None] for m in GRAPHS[graph]]
    base = [np.ones(len(use))] + ([(~d.held[use]).astype(float)] if not d.held[use].all() else [])
    return [cov[:, :2], cov[:, 2:], d.z[use, 2:3] - d.z[use, 2].mean(), *marks, normal(d.cognition[use])[:, None]], np.column_stack(base)


def summary(t):
    """The numbers of one graph: p alone and largest p, shares, squared partial correlations. Age and sex are in every set."""
    M, B = range(3, t.m - 1), t.m
    old, rest = 0b11, sum(1 << j for j in range(t.m - 1))
    out = {"brain": [], "pair": []}
    for i in (2, *M, t.m - 1):
        may = [j for j in range(2, t.m - 1) if j != i]
        sets = supersets(old, may)
        p = t.brain(i, sets)[0]
        out["brain"].append([p[0], p.max(), t.share(i, old), t.share(i, rest & ~(1 << i))])
    ends = [(i, j) for i, j in itertools.combinations(range(2, t.m), 2)]
    for i, j in ends:
        sets = supersets(old, [k for k in range(2, t.m - 1) if k not in (i, j)])
        p0, p1, full = t.pair(i, j, sets, 0)[0], t.pair(i, j, sets, 1)[0], rest & ~(1 << i) & ~(1 << j)
        out["pair"].append([p0[0], p0.max(), p1[0], max(p0.max(), p1.max()), t.same(i, j, old, 0), t.same(i, j, old, 1), t.same(i, j, full, 0), t.same(i, j, full, 1)])
    return np.array(out["brain"]), np.array(out["pair"]), B


VARIANTS = {"main": {}, "one year": {"when": "one"}, "site and settings": {"labels": True}, "double": {"double": True}, "alpha .01": {"alpha": .01}, "with FreeSurfer": {"fs": True}}


def real_one(a, graph, who, variant, name):
    path = a.o / f"local/real_{graph}_{who}_{variant}_{name}.npz"
    if path.exists():
        return
    o, d = VARIANTS[variant], cohort(a.o)
    use = set_of(d, graph, who, o.get("when", "two"))
    if o.get("fs"):
        use = use[d.fs[use]]
    nodes, base = table_of(d, graph, use, o.get("when", "two"))
    if o.get("labels"):
        base = np.column_stack([base, labels(d, use)])
    x = block(a, name, "train" if who == "unseen" else f"rest_{graph}", a.K * (2 if o.get("double") else 1))[use]
    alpha, n = o.get("alpha", ALPHA), len(use)
    def go(w):  # noqa: E306
        t = Tables([v[w] for v in nodes], x[w], base[w])
        return (*summary(t)[:2], pc(t, alpha))
    whole, parts = go(np.arange(n)), []
    for i in range(SUBSETS):  # the same people for every code
        parts.append(go(np.sort(np.random.default_rng([434, 2, list(GRAPHS).index(graph), who == "unseen", list(VARIANTS).index(variant) if variant not in ("double", "alpha .01") else 0, i]).permutation(n)[: round(PART * n)])))
    extra = {}
    if variant == "main":  # the brain's people shuffled: no link may be left
        rng, s = np.random.default_rng([434, 3, len(name)]), []
        for _ in range(200):
            t = Tables(nodes, x[rng.permutation(n)], base)
            s.append(np.concatenate([summary(t)[0][:, :2].T, [pc(t, alpha)[-1, 2:-1]]]))
        extra["shuffled"] = np.array(s)
    put(path, n=n, base=span(base).shape[1], brain=whole[0], pair=whole[1], pc=whole[2], brain_s=np.array([p[0] for p in parts]), pair_s=np.array([p[1] for p in parts]), pc_s=np.array([p[2] for p in parts]), **extra)


def real(a):
    from joblib import Parallel, delayed

    todo = [(g, w, v, n) for v in VARIANTS for g in GRAPHS for w in ("unseen", "everyone") for n in runs([*KINDS, "FreeSurfer"] if v == "with FreeSurfer" else KINDS)]
    Parallel(n_jobs=a.jobs)(delayed(real_one)(a, *t) for t in todo)
    print("REAL", len(todo), flush=True)


def repeat325(a):
    """Stage 325's own graph, its own programs and codes: the saved p values must come out again."""
    import graph325 as M
    import score263 as S263
    from joblib import Parallel, delayed

    a.homes = str(Path(M.G.__file__).parent / "homes.json")
    d, G = M.gather(a), M.G
    trained = len(np.load(a.adni / "bank_n4_96/train_ids.npy", allow_pickle=True))
    def one(s):  # noqa: E306
        x = G.cut(S263.load_code(a.adni / G.CODES["R"][0].format(s), a.adni / "bank_n4_96"), G.K, trained)[0][0][d.rows]
        x = np.column_stack([part / np.sqrt(part.var(0).mean()) for part in np.split(x, M.REGIONS, axis=1)])
        return M.graph(d, x)[0]
    got = Parallel(n_jobs=min(3, a.jobs))(delayed(one)(s) for s in M.SEEDS)
    old = {g["network"]: g["links"] for g in json.loads((a.adni / "stage325/score.json").read_text())["variants"]["T1"]}
    far = max(abs(float(f"{v[i]:.4g}") / old[s][f"{x} {y}"][i] - 1) for s, links in zip(M.SEEDS, got) for (x, y), v in links.items() for i in (0, 1) if old[s][f"{x} {y}"][i] > 0)
    write(a.o / "repeat325.json", {"people": len(d.rows), "p values": 2 * sum(map(len, got)), "largest relative difference": far, "ok": far < 2e-3})
    print("REPEAT", (a.o / "repeat325.json").read_text().replace("\n", ""), flush=True)


# --- the rules --------------------------------------------------------------------------------------------------------


def holm(p):
    p = np.asarray(p, float)
    at, out = np.argsort(p), np.zeros(len(p))
    out[at] = np.minimum(1, np.maximum.accumulate(p[at] * (len(p) - np.arange(len(p)))))
    return out


def gap_of(x, y, factor):
    """x, y: (seeds, 1 + subsets): the number with everyone, then in the subsets. The gap, its 95% interval (people and seeds together), and people alone."""
    g = x - y
    of_people = factor * g[:, 1:].mean(0).std(ddof=1)
    of_seeds = g[:, 0].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0
    se = np.hypot(of_people, of_seeds)
    m = float(g[:, 0].mean())
    return {"gap": m, "low": m - 1.96 * se, "high": m + 1.96 * se, "people only": [m - 1.96 * of_people, m + 1.96 * of_people], "found 4 in 5": 2.8 * se}


def gap_known(g, factor):
    """The same for made-up variables. g: repeats x seeds x halves of the noise. What the two halves share is the luck of the people."""
    both, one = np.cov(g.mean(1).T), g.mean((0, 2))
    se = np.sqrt(factor**2 * max(both[0, 1], 0) + g.mean((1, 2)).var(ddof=1) / len(g) + one.var(ddof=1) / len(one))
    m = float(one.mean())
    return {"gap": m, "low": m - 1.96 * se, "high": m + 1.96 * se, "found 4 in 5": 2.8 * se}


def say(g, line, small=True):
    if abs(g["gap"]) >= line and (g["low"] > 0 or g["high"] < 0):
        return "REAL DIFFERENCE"
    return "NO DIFFERENCE THAT COUNTS" if small and max(abs(g["low"]), abs(g["high"])) < line else "CAN'T TELL"


def seeds_of(k):
    return runs([k])


def result(a):
    out, K, L = {"people": json.loads((a.o / "people.json").read_text()), "pilot": json.loads((a.o / "pilot.json").read_text()), "repeat of stage 325": json.loads((a.o / "repeat325.json").read_text())}, a.K, []
    names, kinds = runs([*KINDS, "FreeSurfer"]), [*KINDS, "FreeSurfer"]
    where = {k: [names.index(n) for n in seeds_of(k)] for k in kinds}
    name_of = lambda k: KINDS[k][0] if k in KINDS else {"FreeSurfer": "FreeSurfer's measures"}.get(k, k)  # noqa: E731
    fine = lambda x: np.round(np.asarray(x, float), 4).tolist()  # noqa: E731
    known_ = {}
    for what in ("main", "all", "double", "measures"):
        g = take(a.o / f"local/known_{what}.npz")
        n, pool = int(g["n"]), int(g["pool"])
        factor, extra = np.sqrt(n / (pool - n)), {"shuffled block": [len(names)], "nothing adjusted for": [len(names) + 1], "the measure itself": [len(names) + 2]}
        r = {"people": n, "of": pool, "link": {}, "false": {}, "left": {}, "gaps": {}}
        for k, at in {**where, **extra}.items():
            if k not in ("nothing adjusted for", "the measure itself"):
                r["link"][k], r["left"][k] = fine(g["link"][:, at].mean((0, 1))), fine(g["left"][:, at].mean((0, 1)))
            r["false"][k] = fine(g["false"][:, at].mean((0, 1, -1)))
        if what == "measures":  # 253 columns are too many to list
            r = {**r, **{w: {k: fine(np.mean(v, -1)) for k, v in r[w].items()} for w in ("link", "false", "left")}}
        mean = g["false"][:, :, 0].mean(2)  # repeats x codes x halves; causes of .3, mean of the measures
        for x, y in PAIRS:
            v = gap_known(mean[:, where[x]] - mean[:, where[y]], factor)
            r["gaps"][f"{x} - {y}"] = {**v, "word": say(v, LINE_KNOWN), "each measure": fine((g["false"][:, where[x], 0].mean((0, 1, -1)) - g["false"][:, where[y], 0].mean((0, 1, -1)))[:7])}
        known_[what] = r
    out["known"] = known_
    g, nodes = take(a.o / "local/known_graph.npz"), [*ROOTS, *MADE, "cognition", "brain"]
    out["known graph"] = {k: {f"{x} - {y}": round(float(np.mean([g[n][:, nodes.index(x), nodes.index(y)] for n in seeds_of(k)])), 3) for x, y in TRUE_LINKS + NO_LINKS} for k in kinds}
    m = known_["main"]
    zero = [np.mean(m["link"][k][0]) for k in (*MAIN, "u", "p", "shuffled block")]
    fair = min(zero) >= .03 and max(zero) <= .07 and abs(np.mean(m["false"]["the measure itself"][0]) - .05) <= .02
    strong = np.mean([np.mean(m["link"][k][SHARES.index(.3)]) for k in MAIN]) >= .5
    out["test"] = {"false links without a cause": fine(zero), "fair": bool(fair), "a link of .3 found": round(float(np.mean([np.mean(m["link"][k][4]) for k in MAIN])), 3), "strong enough": bool(strong)}

    out["graphs"], out["answers"] = {}, {}
    for v, gr, who in itertools.product(VARIANTS, GRAPHS, ("unseen", "everyone")):
        ks = kinds if v == "with FreeSurfer" else list(KINDS)
        G = {k: [take(a.o / f"local/real_{gr}_{who}_{v}_{n}.npz") for n in seeds_of(k)] for k in ks}
        marks = GRAPHS[gr]
        nodes = [*ROOTS, *marks, "cognition", "brain"]
        some = [n for n in nodes if n not in ("age", "sex", "brain")]  # rows of `brain`
        ends = list(itertools.combinations(some, 2))
        r = {"people": int(G["c"][0]["n"]), "columns always adjusted for": int(G["c"][0]["base"]), "nodes": nodes, "share of repeats": {}, "all people": {}, "brain links": {}, "pairs": {}, "gaps": {}}
        for k in ks:
            up = [(i, j) for i, j in itertools.combinations(range(len(nodes)), 2) if j >= 3]
            r["share of repeats"][k] = {f"{nodes[i]}|{nodes[j]}": round(float(np.mean([g["pc_s"][:, i, j].mean() for g in G[k]])), 3) for i, j in up}
            r["all people"][k] = {f"{nodes[i]}|{nodes[j]}": int(sum(g["pc"][i, j] for g in G[k])) for i, j in up}
            mid = np.median([g["brain"] for g in G[k]], 0)
            r["brain links"][k] = {n: {"p": float(f"{mid[i, 0]:.3g}"), "largest p": float(f"{mid[i, 1]:.3g}"), "share": round(mid[i, 2], 4), "share beside the others": round(mid[i, 3], 4)} for i, n in enumerate(some)}
            two_ = np.median([g["pair"] for g in G[k]], 0)
            r["pairs"][k] = {f"{x}|{y}": {w: float(f"{two_[i, j]:.3g}") for j, w in enumerate(("p", "largest p without the brain", "p beside the brain", "largest p", "r2", "r2 beside the brain", "r2 beside the others", "r2 beside the others and the brain"))} for i, (x, y) in enumerate(ends)}
        nets = [k for k in ks if k in MAIN]
        for what, get in (("brain links", lambda k, m: r["brain links"][k][m]), ):
            for col in ("p", "largest p"):
                h = holm([get(k, m)[col] for k in nets for m in marks])
                for (k, m), q in zip(itertools.product(nets, marks), h):
                    r[what][k][m][f"{col}, corrected"] = float(f"{q:.3g}")
            for k, m in itertools.product(nets, marks):
                x = r[what][k][m]
                x["word"] = "DIRECT" if x["largest p, corrected"] < ALPHA else "direct, but not after correction" if x["largest p"] < ALPHA else "linked, not shown beside the others" if x["p, corrected"] < ALPHA else "not found"
        pairs = [f"{x}|{y}" for x, y in ends if x in marks and y in marks]
        h = holm([r["pairs"][k][e]["largest p"] for k in nets for e in pairs])
        for (k, e), q in zip(itertools.product(nets, pairs), h):
            r["pairs"][k][e] |= {"largest p, corrected": float(f"{q:.3g}"), "word": "STAYS LINKED" if q < ALPHA else "stays, but not after correction" if r["pairs"][k][e]["largest p"] < ALPHA else "not shown"}
        at, factor = [some.index(m) for m in marks], np.sqrt(PART / (1 - PART))
        col = lambda k, j, i: np.array([np.r_[g["brain"][i, j].mean(), g["brain_s"][:, i, j].mean(1)] for g in G[k]])  # noqa: E731, B023
        duo = [ends.index((x, y)) for x, y in ends if x in marks and y in marks]
        pair = lambda k: np.array([np.r_[(g["pair"][duo, 6] - g["pair"][duo, 7]).mean(), (g["pair_s"][:, duo, 6] - g["pair_s"][:, duo, 7]).mean(1)] for g in G[k]])  # noqa: E731, B023
        for x, y in PAIRS:
            r["gaps"][f"{x} - {y}"] = {}
            for title, f in (("share beside the others", lambda k: col(k, 3, at)), ("share", lambda k: col(k, 2, at)), ("marker pairs, taken away by the brain", pair)):
                v_ = gap_of(f(x), f(y), factor)
                r["gaps"][f"{x} - {y}"][title] = {**v_, "word": say(v_, LINE_REAL)}
            r["gaps"][f"{x} - {y}"]["each marker, beside the others"] = {m: {**(q := gap_of(col(x, 3, [i]), col(y, 3, [i]), factor * norm.ppf(.995) / 1.96)), "star": bool(abs(q["gap"]) >= LINE_REAL and (q["low"] > 0 or q["high"] < 0))} for m, i in zip(marks, at)}
        if v == "main":
            s = np.concatenate([g["shuffled"] for k in ks for g in G[k]])
            r["shuffled brain"] = {"p below .05": round(float((s[:, 0] < ALPHA).mean()), 4), "largest p below .05": round(float((s[:, 1] < ALPHA).mean()), 4), "linked by PC": round(float(s[:, 2].mean()), 4)}
        out["graphs"][f"{gr}|{who}|{v}"] = r
    power = lambda n, s, c=6: round(float(ncf.sf(F_dist.isf(ALPHA, K, n - c - K), K, n - c - K, (n - c) * s / (1 - s))), 2)  # noqa: E731
    out["power, link to the brain alone (share the components hold .05, .1, .2)"] = {n: [power(v, s) for s in (.05, .1, .2)] for n, v in out["people"]["sets"].items()}
    shuffled = [out["graphs"][f"{g}|{w}|main"]["shuffled brain"]["p below .05"] for g in GRAPHS for w in ("unseen", "everyone")]
    out["gates"] = {"test fair": out["test"]["fair"], "stage 325 repeats": out["repeat of stage 325"]["ok"], "shuffled brain": bool(max(shuffled) <= .07)}
    write(a.o / "result.json", out)
    L += [f"GATES {out['gates']}", f"TEST {out['test']}", f"PILOT chosen {K}"]
    for what in known_:
        r = known_[what]
        L += [f"KNOWN {what}: {r['people']} of {r['of']}"] + [f"  {name_of(k):42s} link by share {[round(float(np.mean(x)), 3) for x in r['link'][k]] if k in r['link'] else '-'}; false link left, cause .3/.5 {[round(float(np.mean(x)), 3) for x in r['false'][k]]}" for k in r["false"]]
        L += [f"  {p}: {v['gap']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}] {v['word']}" for p, v in r["gaps"].items()]
    L += ["KNOWN GRAPH"] + [f"  {name_of(k)}: {v}" for k, v in out["known graph"].items()]
    for title, r in out["graphs"].items():
        L += [f"GRAPH {title}: {r['people']} people, {r.get('shuffled brain', '')}"]
        L += [f"  {name_of(k)}: " + "; ".join(f"{m} {x['p']:.2g}/{x['largest p']:.2g} share {x['share']:.3f}/{x['share beside the others']:.3f} {x.get('word', '')}" for m, x in v.items()) for k, v in r["brain links"].items()]
        L += [f"  {p}: " + "; ".join(f"{w} {x['gap']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}] {x['word']}" for w, x in v.items() if "word" in x) for p, v in r["gaps"].items()]
    (a.o / "result.txt").write_text("\n".join(L) + "\n")
    print("RESULT", out["gates"], flush=True)


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("do", choices=["people", "blocks", "pilot", "known", "repeat325", "real", "result"])
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    a.anchors, a.manifest, a.freesurfer = (str(a.adni / x) for x in ("stage105/anchors.csv", "bank_n4_96/manifest.csv", "stage138/freesurfer.csv"))
    a.any = bool(os.environ.get("S434_ANY"))
    a.train = int(os.environ.get("S434_ANY", N_TRAIN))
    (a.o / "local").mkdir(parents=True, exist_ok=True)
    if a.do in ("known", "real", "result"):
        a.K = json.loads((a.o / "pilot.json").read_text())["chosen"]
    import brain434 as me  # by its name, so that the workers find these functions

    getattr(me, a.do)(a)


if __name__ == "__main__":
    main()
