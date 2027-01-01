"""Stage 325: the PC algorithm (causal-learn) with single regions.

    python pcregions325.py one codes.json direct.json score.json ../stage320/homes.json OUT.json     # one region at a time in the brain's place
    python pcregions325.py all codes.json OUT.json                                                   # all 16 regions as nodes of one graph
    python pcregions325.py null codes.json NODE DRAWS                                                # links that made-up people should not show
    python pcregions325.py fewer codes.json pcregions.json DRAWS                                     # one year's people against random groups as large

codes.json and direct.json hold correlations over people (login325.py). The tests are graph325.py's, worked out again from those correlations:
a region of ten numbers against a node, the F test; two nodes, partial correlation. ``one`` stops unless its p values equal those of score.json.
Cognition is a result: a set that holds it may not explain a link.
"""
import json
import sys
from itertools import combinations

import numpy as np
from causallearn.utils.PCUtils.SkeletonDiscovery import skeleton_discovery
from joblib import Parallel, delayed
from scipy.stats import beta, chi2

from pc325 import BRAIN, COG, NAMES, Saved

NODES, BASE, REGIONS, K, SETS = np.arange(7), np.arange(7, 11), 16, 10, 128
CUTOFFS, MOST = (0.01, 0.05), 3  # with all regions in one graph a link is tested beside at most three others, as in stage 320


def square(lower):
    c = np.zeros((len(lower), len(lower)))
    for i, line in enumerate(lower):
        c[i, : i + 1] = c[: i + 1, i] = line
    return c


def beyond(c, keep, given):
    """The covariance of the columns ``keep`` once the columns ``given`` are adjusted for."""
    return c[np.ix_(keep, keep)] - c[np.ix_(keep, given)] @ np.linalg.solve(c[np.ix_(given, given)], c[np.ix_(given, keep)])


def region_p(c, n, block, y, given):
    """F test: the region's numbers against the columns y, each by itself."""
    left, k, free = beyond(c, np.r_[block, y], given), len(block), n - 1 - len(given)
    xx, xy = left[:k, :k], left[:k, k:]
    return beta.sf((xy * np.linalg.solve(xx, xy)).sum(0) / np.diag(left)[k:], k / 2, (free - k) / 2)


def pair_p(c, n, nodes, given):
    left = beyond(c, nodes, given)
    size = np.sqrt(np.diag(left))
    with np.errstate(divide="ignore"):
        return chi2.sf(-(n - 1 - len(given) - 1.5) * np.log1p(-np.clip(np.abs(left / size / size[:, None]), 0, 1 - 1e-12) ** 2), 1)


def tables(c, n, block, tested=None, m=0):
    """Every test of the graph with this region in the brain's place, laid out as in score.json. ``tested``: the correlations of the m people
    with cognition, its last column; without them cognition gets no link."""
    p, pairs = np.full((8, SETS), np.nan), {f"{a} {b}": np.full((2, SETS), np.nan) for a, b in [*combinations(range(7), 2), *((a, COG) for a in range(7))]}
    for s in range(SETS):
        on, off = [j for j in range(7) if s >> j & 1], [j for j in range(7) if not s >> j & 1]
        given = np.r_[BASE, np.array(on, int)]
        if off:
            p[off, s] = region_p(c, n, block, np.array(off), given)
        p[7, s] = region_p(tested, m, block, [len(tested) - 1], given)[0] if tested is not None else 1.0
        for brain, more in enumerate((given, np.r_[given, block])):
            q = pair_p(c, n, np.array(off, int), more)
            for i, j in combinations(range(len(off)), 2):
                pairs[f"{off[i]} {off[j]}"][brain, s] = q[i, j]
            last = pair_p(tested, m, np.r_[np.array(off, int), len(tested) - 1], more)[-1] if tested is not None else np.ones(8)
            for i, a in enumerate(off):
                pairs[f"{a} {COG}"][brain, s] = last[i]
    return {"p": p, "pairs": pairs}


def pc_links(test, nodes, cutoff, most=None):
    graph = skeleton_discovery(np.zeros((nodes, nodes)), cutoff, test, stable=True, show_progress=False, max_k=most).G.graph
    return (graph != 0) | (graph.T != 0)


def one_region(name, network, g, *what):
    """p alone and largest p of each node's link to the region, and what PC leaves at each cutoff (nodes 0-6 and cognition)."""
    network_ = tables(*what)
    kept = [pc_links(Saved(network_), 9, cutoff)[BRAIN][[*range(7), COG]] for cutoff in CUTOFFS]
    return name, network, g, network_["p"][:, 0], np.nanmax(network_["p"], 1), kept, {k: v[0] for k, v in network_["pairs"].items()}


def one(codes, direct, score, homes, target):
    codes, direct, report = (json.loads(open(f).read()) for f in (codes, direct, score))
    structures = [v["share"] for k, v in json.loads(open(homes).read())["structures"].items() if k.startswith(("Left", "Right"))]
    todo, n, m = [], codes["counts"]["all"], codes["counts"]["tested"]
    for view in ("T1", "FLAIR"):
        for net in codes[view]:
            c, tested = square(net["all"]), square(net["tested"])
            todo += [(view, net["network"], g, c, n, np.arange(11 + g * K, 11 + (g + 1) * K), tested, m) for g in range(REGIONS)]
    todo += [("one year", net["network"], g, square(net["year"]), codes["counts"]["year"], np.arange(11 + g * K, 11 + (g + 1) * K)) for net in codes["T1"] for g in range(REGIONS)]
    c, size = square(direct["volumes"]), direct["counts"]["with volumes"]
    assert len(structures) == len(c) - 11
    for g in range(REGIONS):  # the volumes a region holds a fifth of or more, cut to ten components as in graph325.py
        at = 11 + np.flatnonzero(np.array(structures)[:, g] >= 0.20)
        if len(at):
            way = np.linalg.eigh(c[np.ix_(at, at)])[1][:, ::-1][:, :K]
            turn = np.zeros((len(c), 11 + way.shape[1]))
            turn[range(11), range(11)], turn[at, 11:] = 1, way
            todo.append(("FreeSurfer", 0, g, turn.T @ c @ turn, size, np.arange(11, turn.shape[1])))
    done = Parallel(n_jobs=6)(delayed(one_region)(*t) for t in todo)
    out, worst, pair_worst = {}, 0.0, 0.0
    for name, network, g, alone, most, kept, pairs in done:
        saved = next(v for v in report["variants"][name] if v["network"] == network)
        rows = range(7) if name in ("FreeSurfer", "one year") else range(8)  # no cognition in these two tables
        for j in rows:
            for mine, his in zip((alone[j], most[j]), saved["place"][j][g]):
                worst = max(worst, abs(np.log10(mine / his)))
        if name == "T1":
            pair_worst = max(pair_worst, *(np.nanmax(np.abs(np.log10(v / np.array(saved["pairs"][k][0], dtype=float)))) for k, v in pairs.items()))
        out.setdefault(name, {}).setdefault(str(network), {})[str(g)] = {"alone": alone.tolist(), "largest": most.tolist(), "pc": [k.astype(int).tolist() for k in kept]}
        assert all((k[: len(rows)] >= (most[: len(rows)] < cutoff)).all() for k, cutoff in zip(kept, CUTOFFS)), "a link that every set leaves cannot be dropped by PC"
    print(f"checked against score.json: {len(done)} region graphs; the regions' p values differ by at most {worst:.1e} in log10 p, the pairs' by {pair_worst:.1e}")
    assert worst < 1e-3 and pair_worst < 1e-3
    json.dump(out, open(target, "w"))
    count = lambda name, j, g, get: sum(get(net[str(g)], j) for net in out[name].values() if str(g) in net)  # noqa: E731
    for j in (4, 5, 3, 6, 1, 2, 0, 7):
        for i, cutoff in enumerate(CUTOFFS):
            line = []
            for name in out:
                need = 2 if name != "FreeSurfer" else 1
                pc = [g for g in range(REGIONS) if count(name, j, g, lambda r, j: r["pc"][i][j]) >= need]
                every = [g for g in range(REGIONS) if count(name, j, g, lambda r, j: r["largest"][j] < cutoff) >= need]
                line.append(f"{name}: PC {len(pc)} {pc}, every set {len(every)} {every}")
            print(f"{NAMES[j] if j < 7 else NAMES[COG]}, cutoff {cutoff} | " + " | ".join(line))


# --- all regions in one graph --------------------------------------------------------------------------------------------------


class Blocks:
    """Nodes of any width: 0-15 the regions, 16-22 APOE4 and the biomarkers, 23 cognition. Two regions: Wilks' lambda (Bartlett)."""

    method = "blocks"

    def __init__(self, c, n, tested, m):
        self.people = (c, n), (tested, m)
        self.at = [np.arange(11 + g * K, 11 + (g + 1) * K) for g in range(REGIONS)] + [np.array([j]) for j in range(7)] + [np.array([len(tested) - 1])]
        self.kept = {}

    def size(self, which, nodes):
        key = which, frozenset(nodes)
        if key not in self.kept:
            c = self.people[which][0]
            at = np.concatenate([BASE, *(self.at[j] for j in sorted(key[1]))])
            self.kept[key] = np.linalg.slogdet(c[np.ix_(at, at)])[1]
        return self.kept[key]

    def __call__(self, x, y, s=()):
        s = {int(j) for j in s or ()}
        if 23 in s:
            return 0.0
        which = int(23 in (x, y))
        n, a, b = self.people[which][1], len(self.at[x]), len(self.at[y])
        log = self.size(which, s | {x, y}) + self.size(which, s) - self.size(which, s | {x}) - self.size(which, s | {y})
        free = n - 1 - len(BASE) - sum(len(self.at[j]) for j in s)
        if min(a, b) == 1 < max(a, b):
            return beta.sf(-np.expm1(log), max(a, b) / 2, (free - max(a, b)) / 2)
        return chi2.sf(-(free - (a + b + 1) / 2) * log, a * b)


def all_regions(view, network, c, n, tested, m, cutoff):
    return view, network, cutoff, pc_links(Blocks(c, n, tested, m), 24, cutoff, MOST).astype(int).tolist()


def every(codes, target):
    codes = json.loads(open(codes).read())
    n, m = codes["counts"]["all"], codes["counts"]["tested"]
    todo = [(view, net["network"], square(net["all"]), n, square(net["tested"]), m, cutoff) for cutoff in CUTOFFS for view in ("T1", "FLAIR") for net in codes[view]]
    done = Parallel(n_jobs=6)(delayed(all_regions)(*t) for t in todo)
    json.dump([dict(zip(("view", "network", "cutoff", "links"), d)) for d in done], open(target, "w"))
    names = [f"g{g:02d}" for g in range(REGIONS)] + list(NAMES[:7]) + ["cognition"]
    for cutoff in CUTOFFS:
        for view in ("T1", "FLAIR"):
            votes = sum(np.array(d[3]) for d in done if d[0] == view and d[2] == cutoff)
            around = lambda j: [f"{names[i]} ({votes[j, i]})" for i in range(24) if votes[j, i] >= 1 and i != j]  # noqa: E731
            print(f"all 16 regions in one graph, {view}, cutoff {cutoff} (in how many of 3 networks): " + "; ".join(f"{names[j]}: {', '.join(around(j)) or 'nothing'}" for j in (20, 21, 19, 22, 17, 18, 16, 23))
                  + f"; links between regions in at least 2: {int((votes[:16, :16] >= 2).sum() / 2)} of 120")


# --- made-up people whose biomarker has no link of its own to the region ---------------------------------------------------------


def made_up(c, tested, n, m, block, node, seed):
    """Correlations of n made-up people (the first m with cognition) who are like the real ones, but this node follows the region only
    through the other nodes. Age and sex are taken off beforehand."""
    keep, rng = np.r_[NODES, block], np.random.default_rng([325, 4, node, *seed])
    true, late = beyond(c, keep, BASE), beyond(tested, np.r_[keep, len(tested) - 1], BASE)
    others, x = np.setdiff1d(NODES, [node]), np.arange(7, 7 + K)
    true[np.ix_([node], x)] = true[np.ix_([node], others)] @ np.linalg.solve(true[np.ix_(others, others)], true[np.ix_(others, x)])
    true[np.ix_(x, [node])] = true[np.ix_([node], x)].T
    way = np.linalg.solve(late[:-1, :-1], late[:-1, -1])
    rows = rng.standard_normal((n - 1 - len(BASE), len(keep))) @ np.linalg.cholesky(true).T
    rows = np.column_stack([rows, rows @ way + np.sqrt(late[-1, -1] - late[-1, :-1] @ way) * rng.standard_normal(len(rows))])
    def whole(z):  # noqa: E306
        size = np.sqrt((z**2).sum(0))
        out = np.eye(11 + K + 1)
        at = np.r_[NODES, np.arange(11, 11 + K + 1)]
        out[np.ix_(at, at)] = z.T @ z / size / size[:, None]
        return out
    return whole(rows)[:-1, :-1], whole(rows[: m - 1 - len(BASE)])


def false_link(c, tested, n, m, g, node, seed):
    c, tested = made_up(c, tested, n, m, np.arange(11 + g * K, 11 + (g + 1) * K), node, (g, *seed))
    net = tables(c, n, np.arange(11, 11 + K), tested, m)
    return [pc_links(Saved(net), 9, cutoff)[BRAIN][node] for cutoff in CUTOFFS] + [np.nanmax(net["p"][node]) < cutoff for cutoff in CUTOFFS]


def null(codes, node, draws):
    codes, node = json.loads(open(codes).read()), int(node)
    n, m, nets = codes["counts"]["all"], codes["counts"]["tested"], [(square(t["all"]), square(t["tested"])) for t in codes["T1"]]
    got = np.array(Parallel(n_jobs=5)(delayed(false_link)(*nets[i % 3], n, m, g, node, (i,)) for g in range(REGIONS) for i in range(int(draws))), dtype=float)
    print(f"{NAMES[node]}, {len(got)} made-up studies without a link to the region: PC leaves one in {got[:, 0].mean():.1%} (cutoff .01) and {got[:, 1].mean():.1%} (.05); every set in {got[:, 2].mean():.1%} and {got[:, 3].mean():.1%}")


def group(c, n, size, seed):
    """Correlations in a random group of this size out of the n people, drawn from the n people's correlations alone (normal values: a part's
    cross-products, given the whole's, are the whole's with a matrix beta in the middle)."""
    keep, rng = np.r_[NODES, np.arange(11, len(c))], np.random.default_rng([325, 5, seed])
    low = np.linalg.cholesky(beyond(c, keep, BASE))
    inside, outside = (rng.standard_normal((rows, len(keep))) for rows in (size - 1 - len(BASE), n - size))
    part = np.linalg.solve(np.linalg.cholesky(inside.T @ inside + outside.T @ outside), inside.T)
    part = low @ part @ part.T @ low.T
    out = np.eye(len(c))
    out[np.ix_(keep, keep)] = part / np.sqrt(np.outer(np.diag(part), np.diag(part)))
    return out


def kept_by_group(c, n, size, seed):
    c = group(c, n, size, seed)
    nets = [tables(c, size, np.arange(11 + g * K, 11 + (g + 1) * K)) for g in range(REGIONS)]
    return [[sum(pc_links(Saved(net), 9, cutoff)[BRAIN][node] for net in nets) for cutoff in CUTOFFS] for node in (4, 5)]


def fewer(codes, found, draws):
    codes, found = json.loads(open(codes).read()), json.loads(open(found).read())
    n, size = codes["counts"]["all"], codes["counts"]["year"]
    got = np.array(Parallel(n_jobs=6)(delayed(kept_by_group)(square(codes["T1"][i % 3]["all"]), n, size, i) for i in range(int(draws))))
    for a, node in enumerate((4, 5)):
        for b, cutoff in enumerate(CUTOFFS):
            real = {name: np.mean([sum(r["pc"][b][node] for r in net.values()) for net in found[name].values()]) for name in ("T1", "one year")}
            print(f"{NAMES[node]}, cutoff {cutoff}: regions PC keeps in one network, all {n} people {real['T1']:.1f}, the {size} within one year {real['one year']:.1f}; random groups of {size} {got[:, a, b].mean():.1f}"
                  f" (nine in ten between {np.quantile(got[:, a, b], 0.05):.0f} and {np.quantile(got[:, a, b], 0.95):.0f}); as few as one year's in {np.mean(got[:, a, b] <= real['one year']):.0%} of {len(got)}")


if __name__ == "__main__":
    {"one": one, "all": every, "null": null, "fewer": fewer}[sys.argv[1]](*sys.argv[2:])
