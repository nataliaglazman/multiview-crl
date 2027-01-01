# Stage 410: change one structure in a scan, see how far the code moves. No file is opened here.
import math
import numpy as np
import torch

AXES = (-3, -2, -1)


def _waves(shape, device):
    out = []
    for d, n in zip(AXES, shape):
        k = (torch.fft.rfftfreq if d == -1 else torch.fft.fftfreq)(n, device=device) * 2 * math.pi
        out.append(k.reshape([-1 if e == d else 1 for e in AXES]))
    return out


def blur(x, s):
    k = _waves(x.shape[-3:], x.device)
    g = torch.exp(-0.5 * s**2 * sum(c**2 for c in k))
    return torch.fft.irfftn(torch.fft.rfftn(x, dim=AXES) * g, s=x.shape[-3:], dim=AXES)


def push(d):
    """The smoothest flow whose local growth is d (d must add up to nothing)."""
    k = _waves(d.shape[-3:], d.device)
    f, q = torch.fft.rfftn(d, dim=AXES), sum(c**2 for c in k)
    q[0, 0, 0] = 1
    return torch.stack([torch.fft.irfftn(-1j * c * f / q, s=d.shape[-3:], dim=AXES) for c in k], dim=-4)


def flows(M, near=4.0, soft=1.0):
    """M (s, x, y, z): share of each voxel that belongs to each listed structure.
    Flow t (3, x, y, z; in voxels) makes structure t grow by its own size and leaves the size of every
    other listed structure as it is, to first order. Unlisted tissue nearby gives way."""
    size = M.sum((1, 2, 3))
    free = (1 - M.sum(0)).clamp(0, 1)
    give = blur(M, near).clamp(min=0) * free
    give = give * (size / give.sum((1, 2, 3)))[:, None, None, None]
    u = push(blur(M - give, soft))
    grow = sum((torch.roll(u[:, c], -1, d) - torch.roll(u[:, c], 1, d)) / 2 for c, d in enumerate(AXES))
    D = torch.einsum("rxyz,sxyz->rs", M, grow) / size[:, None]
    return torch.einsum("scxyz,st->tcxyz", u, torch.linalg.inv(D.double()).to(u.dtype)), D


def slope_in(x, brain):
    """Slope of a picture, from neighbours inside the brain only: the cut edge of the brain is not anatomy."""
    out = []
    for d in AXES:
        a, b = torch.roll(brain, -1, d), torch.roll(brain, 1, d)
        out.append(((torch.roll(x, -1, d) - x) * a + (x - torch.roll(x, 1, d)) * b) / (a + b).clamp(min=1))
    return torch.stack(out) * brain


def shift(x, brain, U):
    return -torch.einsum("cxyz,tcxyz->txyz", slope_in(x, brain), U)


def rescale(x, brain):
    """Mean 0 and spread 1 inside the brain, 0 outside, as the bank does."""
    x, n = x * brain, brain.sum()
    m = x.sum(AXES, keepdim=True) / n
    s = ((x**2).sum(AXES, keepdim=True) / n - m**2).clamp(min=1e-12).sqrt()
    return (x - m) / s * brain


def fold_list(n, k=5, seed=0):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)


def _t(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64, device=device)


def ridge_kernel(K, Y, folds, alphas):
    """Predictions for people left out, from products between people K (n, n) and labels Y (n, t).
    The penalty is chosen for each label by leaving one fitted person out."""
    n = len(K)
    pred = torch.zeros_like(Y)
    for out in folds:
        fit = torch.as_tensor(np.setdiff1d(np.arange(n), out), device=K.device)
        out = torch.as_tensor(out, device=K.device)
        k = K[fit][:, fit]
        a = k.mean(0)
        mid = k.mean()
        w, Q = torch.linalg.eigh(k - a - a[:, None] + mid)
        w, ym = w.clamp(min=0), Y[fit].mean(0)
        r = Q.T @ (Y[fit] - ym)
        best, C = torch.full((Y.shape[1],), np.inf, dtype=Y.dtype, device=K.device), torch.zeros_like(r)
        for alpha in alphas:
            c = Q @ (r / (w + alpha)[:, None])
            h = (Q**2 / (w + alpha)).sum(1) - 1 / (len(fit) * alpha)
            e = ((c / h[:, None]) ** 2).sum(0)
            better = e < best
            C[:, better] = c[:, better]
            best = torch.where(better, e, best)
        ko = K[out][:, fit]
        pred[out] = (ko - ko.mean(1, keepdim=True) - a + mid) @ C + ym
    return pred


def read(X, Y, folds, alphas=np.logspace(-3, 5, 17)):
    """The usual straight-line reader (ridge). X (n, p) codes, Y (n, t) sizes. Returns the predictions."""
    pred = torch.zeros_like(Y)
    n, p = X.shape
    for out in folds:
        fit = np.setdiff1d(np.arange(n), out)
        m, s = X[fit].mean(0), X[fit].std(0) + 1e-9
        Z = (X - m) / s
        pred[out] = ridge_kernel(Z @ Z.T / p, Y, [out], alphas)[out]
    return pred


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def forecast(X, D, folds, held, alphas=np.logspace(-3, 5, 17), halves=5, seed=0):
    """What the usual reader should find, worked out from codes and changed scans only.
    X (n, p): codes of the people the reader uses; D (m, t, p): change of the code when part t grows by one
    spread, for m people no network saw. Two halves of these people give the change twice, so that chance
    does not count as signal. The last term is the loss from fitting on a limited number of people."""
    n, p = X.shape
    r = np.random.default_rng(seed)
    score = torch.zeros((len(alphas), D.shape[1]), dtype=X.dtype, device=X.device)
    for out in folds:
        fit, te = np.setdiff1d(np.arange(n), out), out[held[out]]
        m, s = X[fit].mean(0), X[fit].std(0) + 1e-9
        Z, O = (X[fit] - m) / s, (X[te] - m) / s
        w, V = torch.linalg.eigh(Z.T @ Z / len(fit))
        w, T = w.clamp(min=0), (O - O.mean(0)) @ V
        C = T.T @ T / (len(te) - 1)
        E = (D / s) @ V
        for _ in range(halves):
            h = r.permutation(len(D))
            g1, g2 = E[h[: len(h) // 2]].mean(0), E[h[len(h) // 2 :]].mean(0)
            for i, alpha in enumerate(alphas):
                A = 1 / (w + alpha * p / len(fit))
                b1, b2 = g1 * A, g2 * A
                score[i] += (b1 * g2).sum(1) + (b2 * g1).sum(1) - ((b1 @ C) * b2).sum(1) - (A * A * w * C.diagonal()).sum() / len(fit)
    return (score / (halves * len(folds))).max(0).values.clamp(min=0)
