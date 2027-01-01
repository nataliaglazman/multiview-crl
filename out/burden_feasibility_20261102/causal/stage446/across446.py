"""Stage 446: is there a link between two nodes that BOTH scans show? A node read from T1 and from FLAIR; an error that sits in one scan only is not taken for a link.

One side is taken from T1 and the other from FLAIR. What the adjusted-for nodes explain is found with their other scan's reading as the instrument, so that their own errors do not leave part of them behind.
Something measured once (a marker, age, ...) is the same column in both. The two scans need not share coordinates. The test is the project brief's (29 Dec 2026, 18:59 GMT)."""
import numpy as np
from scipy.stats import chi2


def _p(crr, cuu, cru, n, taken):
    k, q = cru.shape
    try:
        lr, lu = np.linalg.cholesky(crr), np.linalg.cholesky(cuu)
    except np.linalg.LinAlgError:
        return 1.0  # the leftovers' covariance is not one: the adjusted-for nodes are read too badly for a test
    m = np.linalg.solve(lr, np.linalg.solve(lu, cru.T).T)
    s = np.clip(np.linalg.svd(m, compute_uv=False), 0, 1 - 1e-9)
    return chi2.sf(-(n - 1 - taken - (k + q + 1) / 2) * np.log1p(-s**2).sum(), k * q)


def _left(C, a, own, other):
    g = lambda i, j: C[np.ix_(i, j)]  # noqa: E731
    pi = np.linalg.solve(g(own, other).T, g(a, other).T).T
    c = g(a, a) - pi @ g(own, a)
    return pi, c - (g(a, own) - pi @ g(own, own)) @ pi.T


def one_way(C, n, a2, b1, S1, S2):
    g = lambda i, j: C[np.ix_(i, j)]  # noqa: E731
    if not len(S1):
        return _p(g(a2, a2), g(b1, b1), g(a2, b1), n, 0)
    try:
        pi, crr = _left(C, a2, S2, S1)
        _, cuu = _left(C, b1, S1, S2)
    except np.linalg.LinAlgError:
        return 1.0
    return _p(crr, cuu, g(a2, b1) - pi @ g(S2, b1), n, len(S1))


def across(C, n, a, b, S):
    """C: covariance over n people. a, b and each of S: (columns in T1, columns in FLAIR)."""
    S1, S2 = [i for s in S for i in s[0]], [i for s in S for i in s[1]]
    return min(1.0, 2 * min(one_way(C, n, a[1], b[0], S1, S2), one_way(C, n, a[0], b[1], S2, S1)))
