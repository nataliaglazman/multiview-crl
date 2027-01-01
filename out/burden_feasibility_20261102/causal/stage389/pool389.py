"""Combine independently trained codes. Arrays have axes run, view, person, unit."""

import numpy as np


def trio(index):
    return [index, (index + 1) % 10, (index + 3) % 10]


def join(codes):
    return np.concatenate(codes, axis=-1)


def whiten(block):
    x = block - block.mean(0)
    cov = x.T @ x / len(x)
    val, vec = np.linalg.eigh(cov)
    ridge = 0.01 * val.mean()
    if ridge <= 0:
        raise ValueError("constant input")
    return (vec / np.sqrt(val + ridge)) @ vec.T


def fit(train):
    """Return a separate centring and projection for each scan type."""
    train = np.asarray(train, dtype=float)
    if train.ndim != 4 or train.shape[1] != 2 or min(train.shape) == 0 or not np.isfinite(train).all():
        raise ValueError("expected paired finite codes for each run")
    runs, _, n, width = train.shape
    maps = np.array([[whiten(view) for view in run] for run in train])
    centre = train.mean(axis=2, keepdims=True)
    x, y = join((train - centre) @ maps)
    u, _, vt = np.linalg.svd(x.T @ y / n, full_matrices=False)
    basis = np.stack([u[:, :width], vt.T[:, :width]])
    basis = basis.reshape(2, runs, width, width).transpose(1, 0, 2, 3)
    weight = maps @ basis
    return [(centre[:, v], weight[:, v]) for v in range(2)]


def project(model, codes):
    """Single-scan inference. codes has shape (runs, people, units)."""
    centre, weight = model
    if codes.ndim != 3 or codes.shape[::2] != centre.shape[::2]:
        raise ValueError("run count or code width changed")
    return ((codes - centre) @ weight).sum(0)


def average_scans(train, new):
    """Return stage 313's two-scan mean for train and new people, without duplicating the result.

    Inputs are (2, people, units) with corresponding T1 and FLAIR rows in one run.
    They must be in the same coordinate system across scans. There is no alignment
    assumption between independently trained runs in join() or project().
    """
    train, new = (np.asarray(x, dtype=float) for x in (train, new))
    if (
        train.ndim != 3
        or train.shape[0] != 2
        or train.shape[1] < 2
        or new.ndim != 3
        or train.shape[::2] != new.shape[::2]
        or not np.isfinite(train).all()
        or not np.isfinite(new).all()
    ):
        raise ValueError("expected two paired scan types with matching code widths")
    mean = train.mean(1, keepdims=True)
    sd = train.std(1, keepdims=True) + 1e-12
    return tuple(((codes - mean) / sd).mean(0) for codes in (train, new))
