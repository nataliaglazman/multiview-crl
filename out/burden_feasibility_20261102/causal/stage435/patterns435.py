"""Fit grouping scores using only the two training arrays, with no anatomy labels."""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch


def digest(bank):
    ids = np.load(bank / "train_ids.npy", allow_pickle=True).astype(str)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate training ids")
    return len(ids), hashlib.sha256("\n".join(ids).encode()).hexdigest()


def standard(x):
    scale = x.std(0)
    if np.any(scale < 1e-10) or not np.isfinite(x).all():
        raise ValueError("invalid training columns")
    return (x - x.mean(0)) / scale


def components(scans, view, k):
    import warm

    n = len(scans)
    still = torch.from_numpy(scans)
    mask = still.amax(0) != still.amin(0)
    near = torch.nn.functional.max_pool3d(mask.float()[None, None], 7, 1, 3)
    at = torch.where(near.flatten() > 0)[0]
    fit = torch.empty((4 * n, len(at)))
    for d in range(4):
        rng = np.random.default_rng([418, 88, d + 1, view])
        for i in range(0, n, 32):
            x = warm.jitter(still[i:i + 32, None], 1.5, 3., rng)
            fit[d*n+i:d*n+i+len(x)] = x.flatten(1).index_select(1, at)
    gram = torch.zeros((4*n, 4*n), dtype=torch.float64)
    proj = torch.zeros((n, 4*n), dtype=torch.float64)
    for i in range(0, len(at), 16384):
        x = fit[:, i:i+16384]
        mean = x.mean(0)
        x = x - mean
        gram += (x @ x.T).double()
        y = still.flatten(1).index_select(1, at[i:i+16384]) - mean
        proj += (y @ x.T).double()
    lam, u = np.linalg.eigh(gram.numpy())
    root, basis = np.sqrt(lam[::-1][:k]), u[:, ::-1][:, :k]
    moved = basis * root
    return standard(moved), (proj.numpy() @ (basis / root) - moved.mean(0)) / moved.std(0)


def shared(first, second):
    a, b = first[0], second[0]
    n, k = a.shape
    def whiten(x):
        v, u = np.linalg.eigh(x.T @ x / n + .1 * np.eye(k))
        return (u / np.sqrt(v)) @ u.T
    wa, wb = whiten(a), whiten(b)
    u, _, vt = np.linalg.svd(wa @ (a.T @ b / n) @ wb)
    x, y = wa @ u[:, :10], wb @ vt.T[:, :10]
    corr = (standard(a @ x) * standard(b @ y)).mean(0)
    return standard((standard(first[1] @ x) + standard(second[1] @ y)) / 2), corr


def fit(bank, dest, n=1121, k=300):
    count, ids = digest(bank)
    if count != n:
        raise ValueError("wrong training count")
    parts = []
    for v, name in enumerate(("t1", "flair")):
        scans = np.load(bank / f"train_{name}.npy", mmap_mode="r")
        if len(scans) != n or (n == 1121 and scans.shape[1:] != (96, 96, 96)):
            raise ValueError("unexpected scan shape")
        parts.append(components(scans.astype(np.float32), v, k))
        print(name, "training components ready", flush=True)
    scores, corr = shared(*parts)
    if scores.shape != (n, 10) or not np.isfinite(scores).all():
        raise ValueError("invalid shared patterns")
    tmp = dest.with_suffix(".partial.npz")
    np.savez(tmp, scores=scores, ids=ids)
    os.replace(tmp, dest)
    print("training correlations", corr.round(4), flush=True)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]))
