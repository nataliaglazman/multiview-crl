"""The other scan type's reader, its settings chosen for that job: learned on one scan type's codes; line's penalty, curve's width and penalty are the ones with the smallest error when each fitting person is left out and read from the OTHER scan type's code."""
import numpy as np

WIDTHS, ALPHAS = (1/16, 1/8, 1/4, 1/2, 1, 2, 4), (1e-3, 1e-2, .1, 1, 10, 100)


def left_out(k, kt, y, own, penalties):
    """k: products of the fitting people's own-type codes, kt: of their other-type codes (rows) with the own-type ones (columns), study means out of all. Errors (penalties, volumes) and what is needed again for the best."""
    s, u = np.linalg.eigh(k)
    s, py, ktu = np.maximum(s, 0), u.T @ y, kt @ u
    err = []
    for q in penalties:
        w = 1 / (s + q)
        a = u @ (w[:, None] * py)                      # the weights of the fitting people
        d = (ktu * u) @ w                              # (kt G)_ii
        under = q * (u**2 @ w) - own                   # 1 - own - h_ii
        err.append((((y - ktu @ (w[:, None] * py) + (d * q / under)[:, None] * a) / (1 - own)[:, None]) ** 2).sum(0))
    return np.array(err), s, u, py, ktu


def read(a, b, y, fit, out, own, ridge, size=None):
    """a: the scan type learned on, b: the one asked (people by numbers, study means out, spread 1 over fit). Guesses for out."""
    x, xt, new, size = a[fit], b[fit], b[out], size or a.shape[1]
    k, kt, ko = x @ x.T, xt @ x.T, new @ x.T
    err, s, u, py, ktu = left_out(k, kt, y, own, ridge)
    lam = np.asarray(ridge)[err.argmin(0)]
    w = 1 / (s[:, None] + lam)
    alpha = u @ (w * py)
    guess, rest = ko @ alpha, y - k @ alpha            # as in the usual reader the curve learns what the line leaves of the people it learned on
    d, under = (ktu * u) @ w, lam * (u**2 @ w) - own[:, None]
    line = (y - kt @ alpha + d * lam / under * alpha) / (1 - own)[:, None]     # the line's error for each fitting person, left out, read from the other scan type
    best, add, chosen = (line**2).sum(0), np.zeros_like(guess), np.full(y.shape[1], -1)
    sq = lambda p, q, pq: np.maximum((p**2).sum(1)[:, None] + (q**2).sum(1) - 2 * pq, 0)
    dk, dt, do = sq(x, x, k), sq(xt, x, kt), sq(new, x, ko)
    for i, g in enumerate(WIDTHS):
        kg, kgt, kgo = (np.exp(-g / size * v) for v in (dk, dt, do))
        s, u = np.linalg.eigh(kg)
        s, pr, ku, kou = np.maximum(s, 0), u.T @ rest, kgt @ u, kgo @ u
        for j, q in enumerate(ALPHAS):
            w = 1 / (s + q)
            wa = w[:, None] * pr
            more = ku @ wa - (((ku * u) @ w) / (u**2 @ w))[:, None] * (u @ wa)   # the curve's guess for each fitting person, left out
            e = ((line - more) ** 2).sum(0)
            on = e < best
            best[on], chosen[on] = e[on], i * len(ALPHAS) + j
            add[:, on] = kou @ wa[:, on]
    return guess + add, lam, chosen
