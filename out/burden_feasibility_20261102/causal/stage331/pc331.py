"""Stage 331: graphs with known links, drawn many at a time. No data are read here.

simulate_tabular (the function behind the simulation's graphs) adds a table to seven brain measures. Stable PC with Fisher's z draws the graph among the measures
and the table. skeletons() finds the same links as causal-learn's pc(stable=True, indep_test="fisherz"), only faster (test331.py and sim331.py compare them)."""

import itertools
from functools import lru_cache

import numpy as np
from scipy.stats import norm

ALPHA, SEVEN, TABLE = 0.05, 7, 5  # the table: three variables, the treatment, the outcome


@lru_cache(None)
def level(p, d):
    """Every set of d of the p nodes: its bits, its place without its last member in the list of d - 1, that last member, and which pairs lie outside it."""
    before = {s: i for i, s in enumerate(itertools.combinations(range(p), d - 1))} if d else {}
    sets, pairs = list(itertools.combinations(range(p), d)), list(itertools.combinations(range(p), 2))
    outside = np.array([[i not in s and j not in s for i, j in pairs] for s in sets])
    return np.array([sum(1 << k for k in s) for s in sets], dtype=np.int64), np.array([before.get(s[:-1], 0) for s in sets]), np.array([s[-1] if s else -1 for s in sets]), outside


def skeletons(cov, n, alpha=ALPHA):
    """cov: (graphs, nodes, nodes), covariances over n people. The links PC keeps, as True and False in the same shape.

    A link goes when a set of d neighbours of either end leaves a partial correlation too small for Fisher's z. Neighbours are fixed at the start of each d."""
    cov = np.asarray(cov, dtype=np.float64)
    graphs, p, _ = cov.shape
    i, j = np.array(list(itertools.combinations(range(p), 2))).T
    power, crit = 1 << np.arange(p), norm.isf(alpha / 2)
    varies = np.einsum("gii->gi", cov) > 1e-30  # a column that is the same for everyone has no links, as in the benchmark
    links = ~np.eye(p, dtype=bool) & varies[:, :, None] & varies[:, None]
    live, left = np.arange(graphs), cov[None]  # left: (sets, graphs still going, nodes, nodes), what each set leaves unexplained
    for d in range(p - 1):
        going = links[live].sum(2).max(1) > d
        if not going.any():
            break
        live, left = live[going], left[:, going]
        bits, parent, last, outside = level(p, d)
        inside = (bits[:, None, None] & ~(links[live] * power).sum(2)) == 0  # (sets, graphs, nodes): the whole set is among the node's neighbours
        need = inside.any((1, 2))  # a set that no node needs is left out; the set without its last member was kept, as neighbours only get fewer
        bits, parent, last, outside, inside = bits[need], parent[need], last[need], outside[need], inside[need]
        if d:
            up, s, g = left[place[parent]], np.arange(len(bits))[:, None], np.arange(len(live))
            row = up[s, g, last[:, None]]  # (sets, graphs, nodes)
            own = row[s, g, last[:, None]]
            left = up - row[..., None] * (row / np.where(own > 0, own, 1)[..., None])[:, :, None]
        place = np.cumsum(need) - 1
        spread = np.einsum("sgii->sgi", left)
        limit = np.tanh(crit / np.sqrt(n - d - 3)) ** 2
        small = left[:, :, i, j] ** 2 < limit * spread[:, :, i] * spread[:, :, j]
        gone = (small & outside[:, None] & (inside[:, :, i] | inside[:, :, j])).any(0)
        g, k = np.nonzero(gone)
        links[live[g], i[k], j[k]] = links[live[g], j[k], i[k]] = False
    return links


def draw(m, held, seeds):
    """The studies on the measures m (people, 7): the table of the people in held, (studies, held, 5), and the true links, (studies, 12, 12)."""
    from eval.causal.tabular_scm import simulate_tabular

    table, truth = [], []
    for s in seeds:
        q = simulate_tabular(m, seed=int(s))
        table.append(np.column_stack([q.covariates, q.discovery_treatment, q.discovery_outcome])[held])
        truth.append(q.adjacency)
    return np.array(table), np.array(truth, dtype=bool)


def parents(truth):
    """(studies, 2): the measure that drives the treatment, and the one that drives the outcome."""
    return truth[:, :SEVEN, -2:].argmax(1)


def covariances(w, x, z):
    """w (rows, people) of 0 and 1, x (people, 7), z (studies, people, 5): (rows, studies, 12, 12)."""
    (k, n), s = w.shape, len(z)
    sd = x.std(0)
    x = np.where(sd > np.finfo(float).eps, (x - x.mean(0)) / np.where(sd > 0, sd, 1), 0)
    v = z.transpose(1, 0, 2)  # (people, studies, 5)
    size = w.sum(1)[:, None]
    mean_x, mean_z = w @ x / size, (w @ v.reshape(n, -1) / size).reshape(k, s, TABLE)
    xx = (w @ (x[:, :, None] * x[:, None]).reshape(n, -1) / size).reshape(k, SEVEN, SEVEN) - mean_x[:, :, None] * mean_x[:, None]
    xz = (w @ (x[:, None, :, None] * v[:, :, None]).reshape(n, -1) / size).reshape(k, s, SEVEN, TABLE) - mean_x[:, None, :, None] * mean_z[:, :, None]
    zz = (w @ (v[..., None] * v[:, :, None]).reshape(n, -1) / size).reshape(k, s, TABLE, TABLE) - mean_z[..., None] * mean_z[:, :, None]
    out = np.empty((k, s, SEVEN + TABLE, SEVEN + TABLE))
    out[..., :SEVEN, :SEVEN], out[..., :SEVEN, SEVEN:], out[..., SEVEN:, :SEVEN], out[..., SEVEN:, SEVEN:] = xx[:, None], xz, xz.swapaxes(2, 3), zz
    return out


def links_of(w, x, z, batch=128):
    """(rows of w, studies, 12, 12): the links found among the people that each row of w keeps. Every row keeps equally many."""
    n = int(w[0].sum())
    assert (w.sum(1) == n).all()
    cov = covariances(w, x, z).reshape(-1, SEVEN + TABLE, SEVEN + TABLE)
    return np.concatenate([skeletons(cov[a : a + batch], n) for a in range(0, len(cov), batch)]).reshape(len(w), len(z), SEVEN + TABLE, SEVEN + TABLE)


GROUPS = ("brain-table", "known", "table")  # the links that count; every link whose truth is known; the links among the table's variables


def f1(links, truth, brain=SEVEN):
    """links (..., studies, nodes, nodes), truth (studies, nodes, nodes). Per group (F1, true links found, false links), each (..., studies)."""
    p = truth.shape[-1]
    i, j = np.array(list(itertools.combinations(range(p), 2))).T  # i < j, and the brain measures come first
    got, true = links[..., i, j], (truth | truth.swapaxes(-1, -2))[:, i, j]
    out = {}
    for name, use in zip(GROUPS, ((i < brain) & (j >= brain), j >= brain, i >= brain)):
        hit, extra, missed = (got & true)[..., use].sum(-1), (got & ~true)[..., use].sum(-1), (~got & true)[..., use].sum(-1)
        out[name] = 2 * hit / np.maximum(2 * hit + extra + missed, 1), hit, extra
    return out


def subsets(n, keep, k, seed=331):
    """(k, n) of 0 and 1: k random sets of `keep` people, nobody twice."""
    r = np.random.default_rng(seed)
    w = np.zeros((k, n))
    for row in w:
        row[r.permutation(n)[:keep]] = 1
    return w
