"""Stage 326's reader for codes joined from blocks: stage 300's `blocks` reader (reader300.read: kernel ridge with, beside
one kernel on the whole code, one kernel per block of units averaged over blocks, alone or mixed half and half; settings
chosen per part by 3-fold CV inside each of stage 96's 5 folds) for any number of own parts and blocks of any widths.
On seven parts and blocks of 8 units read() equals reader300.read (test326.py). read_gpu() is the same reader on the GPU,
solving each ridge directly instead of through an eigendecomposition: the same numbers up to rounding, about twenty times
faster. Both return the R2 of each own part.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for folder in ("stage96", "stage145"):
    sys.path.insert(0, str(HERE.parent / folder))
sys.path.insert(0, str(HERE.parents[1]))
from sklearn.model_selection import KFold  # noqa: E402

C_ALL = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)  # gamma = c / units, as reader300
C_BLOCK = (0.03, 0.1, 0.3, 1.0, 3.0)  # gamma = c / units in the block
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def sqdist(x):
    norms = (x**2).sum(1)
    return np.maximum(norms[:, None] + norms[None] - 2 * x @ x.T, 0.0)


def kernels(x, widths):
    whole = [np.exp(-c / x.shape[1] * sqdist(x)) for c in C_ALL]
    edges = np.cumsum([0, *widths])
    parts = [(w, sqdist(x[:, a:b])) for w, a, b in zip(widths, edges[:-1], edges[1:])]
    block = [sum(np.exp(-c / w * p) for w, p in parts) / len(parts) for c in C_BLOCK]
    return whole + block + [(a + b) / 2 for a in whole for b in block]


def read(code, own, widths):
    """code: subjects x units, its blocks side by side; widths: each block's units. The R2 of each own part."""
    import own_directions as O

    if sum(widths) != code.shape[1]:
        raise ValueError(f"blocks of {widths} units in a code of {code.shape[1]}")
    x, y = O.standardized(code), O.standardized(own)
    ks, predicted = kernels(x, widths), np.empty_like(y)
    for tr, te in O.FOLDS.split(x):
        scores = np.zeros((len(ks), len(ALPHAS), y.shape[1]))
        inner = list(KFold(3).split(tr))
        for i, k in enumerate(ks):
            for a, b in inner:
                itr, ite = tr[a], tr[b]
                values, vectors = np.linalg.eigh(k[np.ix_(itr, itr)])
                turned, out = vectors.T @ y[itr], k[np.ix_(ite, itr)] @ vectors
                centred = ((y[ite] - y[ite].mean(0)) ** 2).sum(0)
                for j, alpha in enumerate(ALPHAS):
                    p = out @ (turned / (np.maximum(values, 0) + alpha)[:, None])
                    scores[i, j] += (1 - ((y[ite] - p) ** 2).sum(0) / centred) / len(inner)
        best = scores.reshape(len(ks) * len(ALPHAS), -1).argmax(0)
        for part, b in enumerate(best):
            k, alpha = ks[b // len(ALPHAS)], ALPHAS[b % len(ALPHAS)]
            inside = k[np.ix_(tr, tr)] + alpha * np.eye(len(tr))
            predicted[te, part] = k[np.ix_(te, tr)] @ np.linalg.solve(inside, y[tr, part])
    return 1 - ((y - predicted) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def read_gpu(code, own, widths):
    """read(), on the GPU in double precision."""
    import own_directions as O
    import torch

    if sum(widths) != code.shape[1]:
        raise ValueError(f"blocks of {widths} units in a code of {code.shape[1]}")
    put = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device="cuda")
    x, y = O.standardized(code), O.standardized(own)
    dist = lambda a: ((a**2).sum(1)[:, None] + (a**2).sum(1)[None] - 2 * a @ a.T).clamp(min=0)
    xt, edges = put(x), np.cumsum([0, *widths])
    d_all, d_parts = dist(xt), [(w, dist(xt[:, a:b])) for w, a, b in zip(widths, edges[:-1], edges[1:])]
    whole = [torch.exp(-c / x.shape[1] * d_all) for c in C_ALL]
    block = [sum(torch.exp(-c / w * p) for w, p in d_parts) / len(d_parts) for c in C_BLOCK]
    ks = torch.stack(whole + block + [(a + b) / 2 for a in whole for b in block])
    yt, predicted = put(y), np.empty_like(y)
    alphas = put(ALPHAS)

    def solve(inside, target):
        """inside: kernels x n x n. Returns the weights, alphas x kernels x n x parts."""
        eye = torch.eye(inside.shape[-1], dtype=torch.float64, device="cuda")
        return torch.stack([torch.cholesky_solve(target.expand(len(inside), -1, -1), torch.linalg.cholesky(inside + a * eye)) for a in alphas])

    for tr, te in O.FOLDS.split(x):
        scores = torch.zeros((len(ks), len(ALPHAS), y.shape[1]), dtype=torch.float64, device="cuda")
        inner = list(KFold(3).split(tr))
        for a, b in inner:
            itr, ite = torch.as_tensor(tr[a], device="cuda"), torch.as_tensor(tr[b], device="cuda")
            p = ks[:, ite][:, :, itr] @ solve(ks[:, itr][:, :, itr], yt[itr])
            truth = yt[ite]
            centred = ((truth - truth.mean(0)) ** 2).sum(0)
            scores += (1 - ((truth - p) ** 2).sum(2) / centred).transpose(0, 1) / len(inner)
        best = scores.reshape(len(ks) * len(ALPHAS), -1).argmax(0).cpu().numpy()
        rows, cols = torch.as_tensor(tr, device="cuda"), torch.as_tensor(te, device="cuda")
        for part, b in enumerate(best):
            k = ks[b // len(ALPHAS)]
            inside = k[rows][:, rows] + ALPHAS[b % len(ALPHAS)] * torch.eye(len(tr), dtype=torch.float64, device="cuda")
            predicted[te, part] = (k[cols][:, rows] @ torch.linalg.solve(inside, yt[rows, part])).cpu().numpy()
    return 1 - ((y - predicted) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
