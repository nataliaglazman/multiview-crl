"""The plain form and the two slopes (RULES.md M2-M4), used by both programs."""
import numpy as np

import price418 as M


def plain(c1, c2, f, idx, T=.1):
    """(loss without each column of f, minus the loss of the code as trained; that loss)."""
    whole = M.loss(M.nrm(c1) @ M.nrm(c2).T, idx, T)
    return np.array([M.loss(M.nrm(M.without(c1, f[:, j])) @ M.nrm(M.without(c2, f[:, j])).T, idx, T) - whole for j in range(f.shape[1])]), whole


def beyond(u, c, seed=0):
    """Columns of u minus their ridge fit from code c, fitted on other people (5 folds; penalty per column by leaving one out inside)."""
    left = np.empty(u.shape)
    for h in np.array_split(np.random.default_rng(seed).permutation(len(u)), 5):
        fit = np.setdiff1d(np.arange(len(u)), h)
        m, t = c[fit].mean(0), u[fit].mean(0)
        a, s, vt = np.linalg.svd(c[fit] - m, full_matrices=False)
        y = a.T @ (u[fit] - t)
        best, w = np.full(u.shape[1], np.inf), np.zeros((c.shape[1], u.shape[1]))
        for lam in s[0]**2 * np.logspace(-5, 2, 29):
            k = s**2 / (s**2 + lam)
            e = (((u[fit] - t - a @ (k[:, None] * y)) / (1 - 1 / len(fit) - (a**2) @ k)[:, None]) ** 2).mean(0)
            on = e < best
            best[on] = e[on]
            w[:, on] = vt.T @ ((s / (s**2 + lam))[:, None] * y[:, on])
        left[h] = u[h] - t - (c[h] - m) @ w
    return (left - left.mean(0)) / left.std(0)


def slopes(c1, c2, g1, g2, idx, T=.1):
    """pull and room for one factor."""
    c = (M.nrm(c1) @ M.nrm(c2).T)[idx[:, :, None], idx[:, None, :]]
    a, b = g1[idx], g2[idx]
    both = a[:, :, None] * b[:, None, :]
    h = c * (a[:, :, None]**2 + b[:, None, :]**2) / 2
    out = []
    for x in (both, h):
        d = np.einsum("bii->bi", x)
        way = []
        for ax in (2, 1):
            q = c / T
            p = np.exp(q - q.max(ax, keepdims=True))
            p /= p.sum(ax, keepdims=True)
            way.append((d - (p * x).sum(ax)).mean())
        out.append(float(np.mean(way) / T))
    return out
