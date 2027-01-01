"""Label-free code transformations. Fit on paired training rows only.

Fit one map per scan type. Both functions return fixed affine maps, with one
set of parameters per source code. Never use test people to form these maps.
"""
import numpy as np


def _standard(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all() or len(a) < 2:
        raise ValueError('Expected a finite feature matrix')
    mean = a.mean(0)
    spread = np.maximum(a.std(0), 1e-10)
    x = (a - mean) / spread
    if not np.any(x):
        raise ValueError('Constant training code')
    return x, mean, spread


def _factor(x):
    # ||XX^T||_F == ||X^TX||_F. Balance their squared correlation statistics.
    return np.linalg.norm(x.T @ x) ** (-0.5)


def fit_combined(first, second, width=128):
    """Returns two matrices and an intercept for transform_combined."""
    x, mx, sx = _standard(first)
    y, my, sy = _standard(second)
    if len(x) != len(y) or not 1 <= width <= min(len(x), x.shape[1]+y.shape[1]):
        raise ValueError('Check row match and output width')
    ax, ay = _factor(x), _factor(y)
    joint = np.column_stack([ax*x, ay*y])
    _, _, vt = np.linalg.svd(joint, full_matrices=False)
    left, right = np.split(vt[:width].T, [x.shape[1]])
    lmap = left * (ax / sx[:, None])
    rmap = right * (ay / sy[:, None])
    return lmap, rmap, -(mx @ lmap + my @ rmap)


def transform_combined(params, first, second):
    lmap, rmap, offset = params
    if len(first) != len(second):
        raise ValueError('Unequal numbers of rows')
    return first @ lmap + second @ rmap + offset


def fit_single(first, second):
    """Return a linear map and offset. Only the first model runs at inference."""
    x, mx, sx = _standard(first)
    y, _, _ = _standard(second)
    g = x.T @ x
    w = np.linalg.solve(g + .01 * np.trace(g) * np.eye(len(g)), x.T @ y)
    pred = x @ w
    if not np.any(pred):
        raise ValueError('No fitted signal')
    metric = _factor(x)**2 * np.eye(len(g)) + _factor(pred)**2 * w @ w.T
    proj = np.linalg.cholesky(metric) / sx[:, None]
    return proj, -(mx @ proj)


def transform_single(params, first):
    proj, offset = params
    return first @ proj + offset
