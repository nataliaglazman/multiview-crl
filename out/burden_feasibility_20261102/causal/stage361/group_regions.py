"""Name the smallest group of regions an outcome can't do without. Rules: stage 361's NOTES.md; first tried in the project's unit-to-factor/groups.

    groups, p = name_groups(codes, y, z=None, k=8, test="plain")

codes: runs x people x (regions * k), the same model trained several times. y: people x outcomes. z: people x things to adjust for.
groups: outcomes x regions, True for the regions named. p: the p-value of all regions together.

All regions start in the group. One at a time, the region whose leaving keeps the strongest evidence moves outside, as long as the group
still adds something once every region outside it is known. What is left is the group.
test "plain": an F test, every number of the group counts the same. "sensitive": a global test, in which numbers that vary more among people
(given the regions outside) count more; it sees weak causes that several regions share, and is less exact for a strong one in one region.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2, norm
from scipy.stats import f as fisher

ALPHA = 0.05


def residual(x, z=None):
    """x without its mean and z, columns of length 1; and how many things were taken out besides the mean."""
    q = np.ones((len(x), 1)) if z is None else np.column_stack([np.ones(len(x)), z])
    u, s, _ = np.linalg.svd(q, full_matrices=False)
    u = u[:, s > 1e-8 * s[0]]
    x = x - u @ (u.T @ x)
    return x / np.linalg.norm(x, axis=0), u.shape[1] - 1


def add_region(gram, with_y, at, k):
    """Move the region at position ``at`` outside: what the others still share with each other and with y once it is known."""
    mine, rest = np.arange(at * k, (at + 1) * k), np.delete(np.arange(len(gram)), np.arange(at * k, (at + 1) * k))
    across = gram[np.ix_(rest, mine)]
    w = np.linalg.solve(gram[np.ix_(mine, mine)], np.column_stack([across.T, with_y[mine]]))
    return gram[np.ix_(rest, rest)] - across @ w[:, :-1], with_y[rest] - across @ w[:, -1]


def gains(gram, with_y, k):
    """How much of y each region explains by itself, given what was already moved outside."""
    m = len(gram) // k
    here = np.arange(m)
    b = with_y.reshape(m, k, 1)
    return (b * np.linalg.solve(gram.reshape(m, k, m, k)[here, :, here], b)).sum((1, 2))


def mixture_tail(q, gram):
    """P(Q > q) for the sum Q of independent chi-squares weighted by gram's eigenvalues, matched on four moments (Liu, Tang and Zhang 2009)."""
    square = gram @ gram
    c1, c2, c3, c4 = np.trace(gram), np.trace(square), (square * gram).sum(), (square * square).sum()
    s1, s2 = c3 / c2**1.5, c4 / c2**2
    if s1 * s1 > s2:
        a = 1 / (s1 - np.sqrt(s1 * s1 - s2))
        shift = max(s1 * a**3 - a * a, 0.0)
        free = a * a - 2 * shift
    else:
        a, shift, free = 1 / s1, 0.0, 1 / s1**2
    at = (q - c1) / np.sqrt(2 * c2) * np.sqrt(2) * a + free + shift
    return float(ncx2.sf(at, free, shift) if shift > 0 else chi2.sf(at, free))


def exact_tail(q, gram):
    """The same tail from the eigenvalues, by a saddlepoint (Kuonen 1999): slower, right to a few percent far out too."""
    w = np.linalg.eigvalsh(gram)
    q, w = q / w[-1], w[w > 1e-10 * w[-1]] / w[-1]
    mean, spread = w.sum(), np.sqrt(2 * (w * w).sum())
    if abs(q - mean) < 1e-3 * spread:  # the formula has a hole at the mean
        return mixture_tail(q, np.diag(w))
    slope = lambda t: (w / (1 - 2 * w * t)).sum() - q  # noqa: E731
    t = brentq(slope, -len(w) / (2 * q) - 1, 0.5 - 0.25 / max(q, 1), xtol=1e-14, rtol=1e-12)
    r = np.sign(t) * np.sqrt(2 * (t * q + 0.5 * np.log(1 - 2 * w * t).sum()))
    v = t * np.sqrt(2 * (w * w / (1 - 2 * w * t) ** 2).sum())
    return float(norm.sf(r + np.log(v / r) / r))


def pooled(p):
    """One p-value from the runs along the first axis: twice the median (one run: its own)."""
    return np.minimum(1, min(len(p), 2) * np.median(p, 0))


def smallest_group(runs, whole, n, taken, k, alpha=ALPHA, test="plain"):
    """runs: (gram, with_y) of each run. whole: the share of y that all regions explain, in each run."""
    regions = len(runs[0][0]) // k
    free = n - 1 - taken - k * regions

    def plain(outside, size):  # outside: the share of y that the regions outside explain, in each run
        return float(pooled(fisher.sf((whole - outside) / (k * size) / ((1 - whole) / free), k * size, free)))

    def sensitive(outside, now, size, tail=exact_tail):
        left = n - 1 - taken - k * (regions - size)
        return float(pooled(np.array([tail((b @ b) * left / (1 - o), g) for o, (g, b) in zip(outside, now)])))

    left, outside, now = list(range(regions)), np.zeros(len(runs)), runs
    first = plain(outside, regions) if test == "plain" else sensitive(outside, now, regions)
    if first >= alpha:
        return [], first
    while len(left) > 1:
        then = outside[:, None] + np.array([gains(g, b, k) for g, b in now])  # runs x candidates: explained once each is outside too
        adds = np.median((whole[:, None] - then) / (1 - whole)[:, None], 0)
        if test == "plain":
            best = int(adds.argmax())  # the smallest p, without ties at 0
            after = [add_region(g, b, best, k) for g, b in now]
            p = plain(then[:, best], len(left) - 1)
        else:
            every = [[add_region(g, b, c, k) for g, b in now] for c in range(len(left))]
            best = int(np.lexsort((-adds, [sensitive(then[:, c], every[c], len(left) - 1, mixture_tail) for c in range(len(left))]))[0])
            after = every[best]
            p = sensitive(then[:, best], after, len(left) - 1)
        if p >= alpha / regions:
            break
        outside, now = then[:, best], after
        left.pop(best)
    return left, first


def prepare(codes, y, z=None):
    y, taken = residual(np.asarray(y, float), z)
    xs = [residual(np.asarray(x, float), z)[0] for x in codes]
    return [(x.T @ x, x.T @ y) for x in xs], taken


def name_groups(codes, y, z=None, k=8, alpha=ALPHA, test="plain"):
    pairs, taken = prepare(codes, y, z)
    explained = np.array([(b * np.linalg.solve(g, b)).sum(0) for g, b in pairs])
    named, ps = np.zeros((y.shape[1], len(pairs[0][0]) // k), bool), np.ones(y.shape[1])
    for j in range(y.shape[1]):
        group, ps[j] = smallest_group([(g, b[:, j]) for g, b in pairs], explained[:, j], len(y), taken, k, alpha=alpha, test=test)
        named[j, group] = True
    return named, ps


def self_test():
    """The fast steps against ordinary least squares, the global test against simulation, and both versions' false alarms on noise."""
    rng = np.random.default_rng(0)
    x, y, z = rng.standard_normal((300, 32)) @ (np.eye(32) + 0.1), rng.standard_normal((300, 1)), rng.standard_normal((300, 2))
    y = y + x[:, [9]] * 0.5 + z[:, [0]]
    pairs, taken = prepare([x], y, z)
    g, b = pairs[0][0], pairs[0][1][:, 0]
    a, c = residual(x, z)[0], residual(y, z)[0][:, 0]

    def rest(regions):
        cols = [i for r in regions for i in range(r * 8, r * 8 + 8)]
        return c - a[:, cols] @ np.linalg.lstsq(a[:, cols], c, rcond=None)[0]

    one = gains(g, b, 8)
    assert np.allclose(one, [1 - (rest([r]) ** 2).sum() for r in range(4)])
    g2, b2 = add_region(g, b, 2, 8)
    assert np.allclose(one[2] + gains(g2, b2, 8), [1 - (rest([2, r]) ** 2).sum() for r in (0, 1, 3)])
    others = [i for i in range(32) if not 16 <= i < 24]
    held = a[:, others] - a[:, 16:24] @ np.linalg.lstsq(a[:, 16:24], a[:, others], rcond=None)[0]
    assert np.allclose(g2, held.T @ held) and np.allclose(b2, held.T @ rest([2]))
    draws = (rng.standard_normal((1000000, len(g2))) ** 2) @ np.linalg.eigvalsh(g2)
    for level in (0.95, 0.5, 0.05, 0.003):
        got, quick = (tail(np.quantile(draws, 1 - level), g2) for tail in (exact_tail, mixture_tail))
        assert abs(got / level - 1) < 0.08 and abs(quick / level - 1) < 0.3, (level, got, quick)
    for test in ("plain", "sensitive"):
        named, p = name_groups([x], y, z, test=test)
        assert named[0].tolist() == [False, True, False, False], (test, named, p)
        named, p = name_groups([x], rng.standard_normal((300, 2000)), z, test=test)
        assert abs((p < 0.05).mean() - 0.05) < 0.015 and np.array_equal(named.any(1), p < 0.05), (test, (p < 0.05).mean())
    print("self-test passed")


if __name__ == "__main__":
    self_test()
