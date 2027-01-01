"""Checks of engine446 on made-up data: p values against plain regressions, `more` against a graph built whole, PC on graphs whose truth is known."""
import numpy as np
import engine446 as E
from scipy.stats import f as F

r = np.random.default_rng(0)
n = 400
base = np.column_stack([np.ones(n), r.standard_normal(n)])
nodes = [r.standard_normal((n, w)) + r.standard_normal((n, 1)) * .3 for w in (3, 2, 1, 4, 1)]
nodes[1] = nodes[1] + nodes[0][:, :2] * .3
t = E.Graph(nodes, base)
whole = [np.column_stack([x]) for x in nodes]
last = list(E.Graph(nodes[:-1], base).more(nodes[-1], base))[0]
for i, j, s in ((0, 2, ()), (0, 2, (1, 3)), (2, 4, (0, 1, 3)), (3, 4, (0,)), (4, 1, (2, 3))):
    bits = np.array([sum(1 << k for k in s)])
    a, b = (i, j) if nodes[j].shape[1] == 1 else (j, i)
    Z = np.column_stack([base, *(nodes[k] for k in s)])
    rss = lambda M, y: ((y - M @ np.linalg.lstsq(M, y, rcond=None)[0]) ** 2).sum()
    y = nodes[b]
    if y.shape[1] == 1:
        A, C = rss(Z, y), rss(np.column_stack([Z, nodes[a]]), y)
        q, d = nodes[a].shape[1], n - Z.shape[1] - nodes[a].shape[1]
        assert abs(F.sf((A - C) / q / (C / d), q, d) - t.p(i, j, bits)[0]) < 1e-9
    assert abs(last.p(i, j, bits)[0] - t.p(i, j, bits)[0]) < 1e-9
z = lambda: r.standard_normal((5000, 1))
a, b = z(), z(); c = a + b + z(); d = c + z(); e = np.ones((5000, 1))
near, sep = E.pc(E.Graph([a, b, c, d], e)); o = E.arrows(near[-1], sep)
assert (near[-1] == np.array([[0, 0, 1, 0], [0, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], bool)).all() and o.sum() == 3 and o[0, 2] and o[1, 2] and o[2, 3]
a = z(); b = a + z(); c = b + z()
near, sep = E.pc(E.Graph([a, b, c], e)); assert not near[-1][0, 2] and E.arrows(near[-1], sep).sum() == 0
o = E.arrows(*(lambda x: (x[0][-1], x[1]))(E.pc(E.Graph([a, b, c], e), roots=(0,))), roots=(0,)); assert o[0, 1] and o[1, 2] and o.sum() == 2
print("self test passed")

# the across-scan table against the plain one, one test at a time
import time
from across446 import across
n, k = 180, 3
c = r.standard_normal((n, 12))
x1, x2 = ([c @ r.standard_normal((12, k)) * .5 + r.standard_normal((n, k)) for _ in range(16)] for _ in (0, 1))
x1[4], x2[4], x1[9], x2[9] = x1[4][:, :2], x2[4][:, :2], x1[9][:, :1], x2[9][:, :1]
ones, y = r.standard_normal((n, 7)) + c[:, :1] * .5, r.standard_normal((n, 2)) + c[:, 1:2]
base = np.column_stack([np.ones(n), r.standard_normal((n, 2))])
t0 = time.time(); t = E.Across(x1, x2, ones, base, 3); t1 = time.time(); steps, sep = E.pc(t, roots=(16, 17), sink=22); print("a table of", len(t.log), "sets", round(t1 - t0, 2), "s; PC", round(time.time() - t1, 2), "s")
q = E.B.span(base); v = np.column_stack([*x1, *x2, ones, y]); v = v - q @ (q.T @ v); C = v.T @ v
at = np.r_[0, np.cumsum([x.shape[1] for x in x1])]; W = at[-1]
node = [(list(range(at[g], at[g + 1])), list(range(W + at[g], W + at[g + 1]))) for g in range(16)] + [([2 * W + j], [2 * W + j]) for j in range(9)]
worst = 0
for _ in range(300):
    i, j, *s = r.permutation(23)[: 2 + r.integers(0, 4)]
    worst = max(worst, abs(across(C, n - 2, node[i], node[j], [node[z] for z in s]) - t.p(i, j, np.array([sum(1 << int(z) for z in s)]))[0]))
t0 = time.time(); m = list(E.Across(x1, x2, ones[:, :2], base, 3, y).more()); print("one more node", round(time.time() - t0, 2), "s")
for _ in range(300):
    e = r.integers(2); i, j, *s = r.permutation(19)[: 2 + r.integers(0, 4)]
    real = lambda z: node[z] if z < 18 else node[23 + e]
    worst = max(worst, abs(across(C, n - 2, real(i), real(j), [real(z) for z in s]) - m[e].p(i, j, np.array([sum(1 << int(z) for z in s)]))[0]))
print("against the plain program, largest difference", worst); assert worst < 1e-6
