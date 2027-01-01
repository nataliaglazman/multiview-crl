"""Stage 446: PC with nodes of any width, from tables of log-determinants. Wilks' lambda as an F test (stage 434's p_of) for every pair of nodes."""
from itertools import combinations

import brain434 as B
import numpy as np
from scipy.stats import chi2
from scipy.stats import f as F_dist

ALPHA = .05
_combos = {}


def combos(n, k):
    if (n, k) not in _combos:
        _combos[n, k] = np.array(list(combinations(range(n), k)), int).reshape(-1, k) if k else np.zeros((1, 0), int)
    return _combos[n, k]


_lines = {}


def line(p, q, left, alpha):
    """Wilks' lambda (its logarithm) at which p_of gives alpha, for 0, 1, ... free numbers: a link stays where the logarithm lies below."""
    if (p, q, alpha) not in _lines or len(_lines[p, q, alpha]) <= left:
        n = np.arange(max(left, 1600) + 1)
        a = p * p + q * q - 5
        t = np.sqrt((p * p * q * q - 4) / a) if a > 0 and p * q > 2 else 1.0
        d1, d2 = p * q, (n - (p + q + 1) / 2) * t - p * q / 2 + 1
        with np.errstate(all="ignore"):
            _lines[p, q, alpha] = -t * np.log1p(F_dist.isf(alpha, d1, d2) * d1 / d2)
    return _lines[p, q, alpha]


def clean(x, base):
    q = B.span(base)
    x = x - q @ (q.T @ x)
    return x / np.linalg.norm(x, axis=0), q.shape[1]


class Graph:
    """nodes: people x columns each. base: always adjusted for (with the ones). deep: the largest number of other nodes a link is tested beside."""

    def __init__(s, nodes, base, deep=3):
        s.v, taken = clean(np.column_stack(nodes), base)
        s.m, s.free, s.deep = len(nodes), len(s.v) - taken, deep
        s.wide = [n.shape[1] for n in nodes]
        ends = np.cumsum(s.wide)
        s.at, s.c = [np.arange(e - w, e) for e, w in zip(ends, s.wide)], s.v.T @ s.v
        s.log, s.cols = np.zeros(1 << s.m), np.zeros(1 << s.m, np.int32)
        for bits, ix in s.sets(min(deep + 2, s.m)):
            s.log[bits] = np.linalg.slogdet(s.c[ix[:, :, None], ix[:, None, :]])[1]
            s.cols[bits] = ix.shape[1]

    def sets(s, most, step=2000):
        wide = np.array(s.wide)
        for k in range(1, most + 1):
            c = combos(s.m, k)
            total, bits = wide[c].sum(1), (1 << c).sum(1)
            for w in np.unique(total):
                on = np.flatnonzero(total == w)
                for part in np.split(on, range(step, len(on), step)):
                    yield bits[part], np.array([np.concatenate([s.at[j] for j in c[i]]) for i in part])

    def lam(s, i, j, sets):
        a, b, d = 1 << i, 1 << j, s.log
        return d[sets | a | b] + d[sets] - d[sets | a] - d[sets | b]

    def p(s, i, j, sets):
        return B.p_of(s.lam(i, j, sets), s.wide[i], s.wide[j], s.free - s.cols[sets])

    def all_linked(s, i, j, sets, alpha):
        return bool((s.lam(i, j, sets) < line(s.wide[i], s.wide[j], s.free, alpha)[s.free - s.cols[sets]]).all())

    def more(s, y, base):
        """One more node of one column, for each column of y in turn (made-up markers)."""
        y = clean(y, base)[0]
        b, bits, left = s.v.T @ y, [np.zeros(1, int)], [np.zeros((1, y.shape[1]))]
        for on, ix in s.sets(min(s.deep + 1, s.m), 200):
            bits.append(on)
            left.append(np.log1p(-(b[ix] * np.linalg.solve(s.c[ix[:, :, None], ix[:, None, :]], b[ix])).sum(1)))
        bits, left = np.concatenate(bits), np.concatenate(left)
        for j in range(y.shape[1]):
            t = object.__new__(Graph)
            t.m, t.free, t.deep, t.wide = s.m + 1, s.free, s.deep, [*s.wide, 1]
            t.log, t.cols = np.concatenate([s.log, np.zeros(1 << s.m)]), np.concatenate([s.cols, s.cols + 1])
            t.log[bits | 1 << s.m] = s.log[bits] + left[:, j]
            yield t


def pc(t, roots=(), sink=None, deep=None, alpha=ALPHA):
    """Stable PC's skeleton. roots can't be effects, and links among them are not asked about; sink can't be a cause and is never adjusted for.
    Returns the links left after each number of other nodes, and for each lost link the set that took it away (the one with the largest p)."""
    near, sep, steps = ~np.eye(t.m, dtype=bool), {}, []
    pairs = [(i, j) for i, j in combinations(range(t.m), 2) if not (i in roots and j in roots)]
    for size in range((t.deep if deep is None else deep) + 1):
        then = [np.flatnonzero(r) for r in near]
        for i, j in pairs:
            if not near[i, j]:
                continue
            best = (alpha, None)
            for one in {tuple(x for x in then[i] if x not in (j, sink)), tuple(x for x in then[j] if x not in (i, sink))}:
                if len(one) >= size:
                    sets = (1 << np.array(one, int))[combos(len(one), size)].sum(1) if size else np.zeros(1, int)
                    if t.all_linked(i, j, sets, alpha):
                        continue
                    p = t.p(i, j, sets)
                    k = int(p.argmax())
                    if p[k] > best[0]:
                        best = (p[k], int(sets[k]))
            if best[1] is not None:
                near[i, j] = near[j, i] = False
                sep[i, j] = best[1]
        steps.append(near.copy())
    return steps, sep


def arrows(near, sep, roots=(), sink=None):
    """PC's arrows, with what is known beforehand (roots, sink) put in first. out[i, j]: i -> j. Colliders from the saved sets; a pair that two colliders pull both ways stays without an arrow; then Meek's rules 1 to 3."""
    m, out = len(near), np.zeros(near.shape, bool)
    for r in roots:
        out[r, near[r]] = True
        out[r, list(roots)] = False
    if sink is not None:
        out[near[sink], sink] = True
    want = np.zeros_like(out)
    for k in range(m):
        if k in roots:
            continue
        for i, j in combinations(np.flatnonzero(near[k]), 2):
            if not near[i, j] and (i, j) in sep and not sep[i, j] >> k & 1 and sink not in (i, j):
                want[i, k] = want[j, k] = True
    fixed = out | out.T
    out |= want & ~want.T & ~fixed
    while True:
        free = near & ~out & ~out.T
        for r in roots:
            free[np.ix_(list(roots), list(roots))] = False
        new = np.zeros_like(out)
        for j, k in np.argwhere(free):
            into = out[:, j]
            new[j, k] = (into & ~near[k]).any() or (out[j] & out[:, k]).any()  # rules 1 and 2
            if not new[j, k]:
                two = np.flatnonzero(free[j] & out[:, k])  # rule 3
                new[j, k] = any(not near[a, b] for a, b in combinations(two, 2))
        new &= ~new.T
        if not new.any():
            return out
        out |= new


class Across:
    """The same table for the test that only counts what both scans show (across446.py), worked out for every pair at once. x1, x2: for each parcel people x patterns, from T1 and from FLAIR, equally many in both; ones: people x scalars, measured once. Nodes: the parcels, then the scalars."""

    def __init__(s, x1, x2, ones, base, deep=3, y=None):
        width = [x.shape[1] for x in x1]
        s.g, s.k, s.deep = len(x1), max(width), deep
        # a parcel with fewer patterns is filled up with columns of its own that nothing else can go with; they are counted nowhere
        fill = lambda xs: [np.column_stack([x, np.zeros((len(x), s.k - x.shape[1]))]) for x in xs]  # noqa: E731
        empty = np.concatenate([np.arange(s.k) >= w for w in width])
        x1, x2 = fill(x1), fill(x2)
        cols = np.column_stack([*x1, *x2, ones] + ([y] if y is not None else []))
        q = B.span(base)
        v, taken = cols - q @ (q.T @ cols), q.shape[1]
        v = v / np.where((size := np.linalg.norm(v, axis=0)) > 1e-9, size, 1)
        s.free = len(v) - taken
        w, o = s.g * s.k, cols.shape[1] - 2 * s.g * s.k
        a, b = v[:, [*range(w), *range(2 * w, 2 * w + o)]], v[:, w:]
        s.C11, s.C22, s.C21 = a.T @ a, b.T @ b, b.T @ a
        for C in (s.C11, s.C22, s.C21):
            C[np.flatnonzero(empty)], C[:, np.flatnonzero(empty)] = 0, 0
            C[np.flatnonzero(empty), np.flatnonzero(empty)] = 1
        s.m, s.extra = s.g + ones.shape[1], 0 if y is None else y.shape[1]
        s.at = [np.arange(j * s.k, (j + 1) * s.k) for j in range(s.g)] + [np.array([w + j]) for j in range(o)]
        sets = [c for d in range(deep + 1) for c in combos(s.m, d)]
        s.place = np.full(1 << (s.m + (s.extra > 0)), -1, np.int32)
        s.place[[sum(1 << int(j) for j in c) for c in sets]] = np.arange(len(sets))
        n = s.m + s.extra
        s.wide = width + [1] * (s.m - s.g)
        s.log, s.cols = s.table(sets, n), np.array([sum(s.wide[j] for j in c) for c in sets])

    def table(s, sets, n):
        """For every set: the logarithm of 1 - squared correlations left between node i seen in FLAIR and node j seen in T1. n: how many nodes to give."""
        out, sizes = np.zeros((len(sets), n, n), np.float64), np.array([sum(len(s.at[j]) for j in c) for c in sets])
        g, k, d = s.g, s.k, s.g * s.k
        use = np.arange(d + n - g)
        C11, C22, C21 = s.C11, s.C22, s.C21
        for size in np.unique(sizes):
            for part in np.split(on := np.flatnonzero(sizes == size), range(64, len(on), 64)):
                X = np.repeat(C21[np.ix_(use, use)][None], len(part), 0)
                U, V = np.repeat(C11[np.ix_(use, use)][None], len(part), 0), np.repeat(C22[np.ix_(use, use)][None], len(part), 0)
                if size:
                    ix = np.array([np.concatenate([s.at[j] for j in sets[q]]) for q in part])
                    r, c = ix[:, :, None], ix[:, None, :]
                    S21 = C21[r, c]
                    S1u, S1U, S2V = C21[ix][:, :, use], C11[ix][:, :, use], C22[ix][:, :, use]  # rows: the set's columns
                    aS = C21[:, ix].transpose(1, 0, 2)[:, use]  # FLAIR of everything with the set in T1
                    Pv = np.linalg.solve(S21.transpose(0, 2, 1), aS.transpose(0, 2, 1)).transpose(0, 2, 1)
                    Pu = np.linalg.solve(S21, S1u).transpose(0, 2, 1)
                    X = X - Pv @ S1u
                    a = Pv @ S2V
                    V = V - a - a.transpose(0, 2, 1) + Pv @ C22[r, c] @ Pv.transpose(0, 2, 1)
                    a = Pu @ S1U
                    U = U - a - a.transpose(0, 2, 1) + Pu @ C11[r, c] @ Pu.transpose(0, 2, 1)
                b = len(part)
                diag = lambda M: M[:, :d, :d].reshape(b, g, k, g, k)[:, np.arange(g), :, np.arange(g)].transpose(1, 0, 2, 3)  # noqa: E731, B023
                dv, du = diag(V).copy(), diag(U).copy()
                sv, su = np.einsum("bii->bi", V)[:, d:], np.einsum("bii->bi", U)[:, d:]
                for q, i in enumerate(part):
                    for j in sets[i]:  # the set itself: nothing left, not read
                        if j < g:
                            dv[q, j] = du[q, j] = np.eye(k)
                            X[q, s.at[j]], X[q, :, s.at[j]] = 0, 0
                        elif j < n:
                            sv[q, j - g] = su[q, j - g] = 1
                            X[q, d + j - g], X[q, :, d + j - g] = 0, 0
                wv, wu = np.linalg.inv(np.linalg.cholesky(dv)), np.linalg.inv(np.linalg.cholesky(du))
                sv, su = np.sqrt(sv), np.sqrt(su)
                M = wv[:, :, None] @ X[:, :d, :d].reshape(b, g, k, g, k).transpose(0, 1, 3, 2, 4) @ wu[:, None].swapaxes(-1, -2)
                I = np.eye(k)
                res = np.zeros((b, n, n))
                res[:, :g, :g] = np.linalg.slogdet(I * (1 + 1e-12) - M @ M.swapaxes(-1, -2))[1]
                m1 = (wv @ X[:, :d, d:].reshape(b, g, k, -1)) / su[:, None, None]
                res[:, :g, g:] = np.log1p(-np.clip((m1**2).sum(2), 0, 1 - 1e-12))
                m2 = (wu @ X[:, d:, :d].transpose(0, 2, 1).reshape(b, g, k, -1)) / sv[:, None, None]
                res[:, g:, :g] = np.log1p(-np.clip((m2**2).sum(2), 0, 1 - 1e-12)).transpose(0, 2, 1)
                res[:, g:, g:] = np.log1p(-np.clip((X[:, d:, d:] / sv[:, :, None] / su[:, None]) ** 2, 0, 1 - 1e-12))
                out[part] = res
        return out

    def p(s, i, j, sets):
        at = s.place[sets]
        k, q = s.wide[i], s.wide[j]
        stat = -(s.free - s.cols[at] - (k + q + 1) / 2) * np.minimum(s.log[at, i, j], s.log[at, j, i])
        return np.minimum(1, 2 * chi2.sf(stat, k * q))

    def all_linked(s, i, j, sets, alpha):
        at = s.place[sets]
        k, q = s.wide[i], s.wide[j]
        if (k * q, alpha) not in _lines:
            _lines[k * q, alpha] = chi2.isf(alpha / 2, k * q)
        return bool((-(s.free - s.cols[at] - (k + q + 1) / 2) * np.minimum(s.log[at, i, j], s.log[at, j, i]) > _lines[k * q, alpha]).all())

    def more(s):
        """One more node, for each column of y in turn."""
        with_y = [c for d in range(s.deep) for c in combos(s.m, d)]
        first = len(s.log)
        place = s.place.copy()
        bits = np.array([sum(1 << int(j) for j in c) for c in with_y])
        place[bits | 1 << s.m] = first + np.arange(len(with_y))
        for e in range(s.extra):
            t = object.__new__(Across)
            t.free, t.wide, t.m, t.deep, t.place = s.free, [*s.wide, 1], s.m + 1, s.deep, place
            node = s.m + e
            keep = [*range(s.m), node]
            beside = np.zeros((len(with_y), s.m + 1, s.m + 1))
            beside[:, : s.m, : s.m] = s.table([[*c, node] for c in with_y], s.m)
            t.log = np.concatenate([s.log[:, keep][:, :, keep], beside])
            t.cols = np.concatenate([s.cols, [1 + sum(s.wide[j] for j in c) for c in with_y]])
            yield t
