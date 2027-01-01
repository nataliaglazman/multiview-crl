"""Stage 374, the patch test: how well does a code predict a person's scan, cube by cube, and does one model's codes hold something another model's lost? Rules in NOTES.md.

  patterns / summarise   a scan cut into 4x4x4 cubes, each cube 4 numbers: its mean and the top 3 patterns of the rest (fitted on the training people)
  read                   out-of-fold predictions of all cubes from one code (stage 260's wide reader, own_directions' folds)
  Reads                  per run: R2 of every cube, on all people and on 1,000 resamples of them
  judge                  three runs against three: the cubes that count for X
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAUSAL, ROOT = HERE.parent, HERE.parents[1]
for p in ("stage260", "stage251", "stage187", "stage208", "stage90", "stage96", "stage289", "stage287", "stage222"):
    sys.path.append(str(CAUSAL / p))
sys.path[1:1] = [str(ROOT), str(ROOT.parents[0] / "regional_pilot_20261028/shim"), str(ROOT.parents[1])]

SIDE, KEEP, BOOTS = 4, 3, 1000
MARGIN, SHARE, LEVEL = 0.03, 0.80, 95


def cubes(x):
    """(people, 64, 64, 64) -> (people, 4096 cubes, 64 voxels)."""
    n, k = len(x), x.shape[1] // SIDE
    return np.asarray(x, np.float32).reshape(n, k, SIDE, k, SIDE, k, SIDE).transpose(0, 1, 3, 5, 2, 4, 6).reshape(n, k**3, SIDE**3)


def brain(train, step=100):
    """The cubes at least half inside the brain (a voxel is brain if it is not background in at least half of the training people)."""
    share = np.zeros(train.shape[1:])
    for a in range(0, len(train), step):
        share += (np.asarray(train[a : a + step]) != 0).sum(0)
    inside = (share / len(train) >= 0.5).astype(np.float32)
    return np.where(cubes(inside[None])[0].mean(1) >= 0.5)[0]


def patterns(train, kept, step=100):
    """(mean of each voxel, 4 directions per cube): the cube's mean as a unit direction, then the top 3 patterns of the rest."""
    m, s = 0.0, 0.0
    for a in range(0, len(train), step):
        c = cubes(train[a : a + step])[:, kept].astype(np.float64)
        m, s = m + c.sum(0), s + np.einsum("ncv,ncw->cvw", c, c)
    m /= len(train)
    s = s / len(train) - np.einsum("cv,cw->cvw", m, m)
    one = np.full(SIDE**3, 1 / np.sqrt(SIDE**3))
    q = np.eye(SIDE**3) - np.outer(one, one)
    top = np.linalg.eigh(q @ s @ q)[1][:, :, ::-1][:, :, :KEEP]
    return m, np.concatenate([np.broadcast_to(one[None, :, None], (len(kept), SIDE**3, 1)), top], 2)


def summarise(x, kept, fitted, step=100):
    """(people, cubes, 4)."""
    m, w = fitted
    return np.concatenate([np.einsum("ncv,cvk->nck", cubes(x[a : a + step])[:, kept] - m, w) for a in range(0, len(x), step)])


def folds(n):
    import own_directions
    return list(own_directions.FOLDS.split(np.zeros(n)))


def read(code, y):
    """Out-of-fold predictions of every column of y from the code, with stage 260's wide reader."""
    import score260 as R
    from panel_check import LooKernel
    g, out = R.GRIDS["wide"], np.empty_like(y)
    for tr, te in folds(len(code)):
        kern = LooKernel(code[tr], code[te], gammas=g["gammas"], alphas=g["alphas"])
        mean = y[tr].mean(0)
        out[te] = R.kprime_columns(kern, y[tr] - mean, g["ridge"])[0] + mean
    return out


def weights(n, boots=BOOTS, key=374):
    """(1 + boots, people): everyone once, then how often each person is drawn."""
    rng = np.random.default_rng(key)
    return np.vstack([np.ones(n), [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(boots)]]).astype(np.float64)


def scores(y, predicted, w):
    """R2 of every cube on all people and on each resample: (1 + boots, cubes). y: (people, cubes, 4)."""
    err, n = ((y - predicted) ** 2).sum(2), w.sum(1)[:, None]
    total = w @ (y**2).sum(2) - sum((w @ y[:, :, k]) ** 2 for k in range(y.shape[2])) / n
    return (1 - (w @ err) / total).astype(np.float32)


def judge(x, y, form="d1", margin=MARGIN, share=SHARE, bent=None):
    """x, y: three runs each, (runs, 1 + boots, cubes). Which cubes count for X, and D there. Forms: "off", no rule for bends; "d1", Y keeps at most `share` of what X keeps;
    "d2", Y's general loss (the middle ratio of Y to X over the cubes X reads at .10 or more, at most 1) is taken off X first;
    "d3", X is replaced by bent copies of itself (`bent`, (runs, flows, 1 + boots, cubes)), the mean over flows; "d3w", in every cube the flow that costs each run most. What counts is then more than a bend takes."""
    x, y = np.asarray(x), np.asarray(y)
    if form in ("d3", "d3w"):
        b = np.asarray(bent)
        worst = b[:, :, 0].argmin(1)  # (runs, cubes): chosen on all people, kept in every resample
        x = b.mean(1) if form == "d3" else np.take_along_axis(b, worst[:, None, None, :], 1)[:, 0]
    mx, my = x.mean(0), y.mean(0)
    s = np.ones(len(mx))
    if form == "d2":
        ok = mx[0] >= 0.10
        s = np.minimum(np.median(my[:, ok] / np.maximum(mx[:, ok], 1e-3), axis=1), 1.0) if ok.any() else s
    gap = s[:, None] * mx - my
    d, dev = gap[0], gap[1:] - gap[0]
    se = np.maximum(dev.std(0), 1e-9)
    low = d - np.percentile((dev / se).max(1), LEVEL) * se
    counts = (d >= margin) & (low > 0) & (s[0] * x[:, 0].min(0) > y[:, 0].max(0))
    if form == "d1":
        counts &= my[0] <= share * mx[0]
    return counts, d


def bend(code, gamma, key):
    """The code put through stage 249's flow (as copied and tested in stage 289), and back."""
    from core289 import make_flow
    z = (code - code.mean(0)) / code.std(0)
    f, back = make_flow(np.random.default_rng(key), z.shape[1], gamma)
    return f(z), back, z


def recovery(code, gamma, key):
    b, _, z = bend(code, gamma, key)
    from fast374 import read as fast
    p = fast(b, z)
    return float((1 - ((z - p) ** 2).sum(0) / ((z - z.mean(0)) ** 2).sum(0)).mean())


def bend_to(code, key, goal=0.9, tol=0.005):
    """The strength at which the reader gets `goal` (+-tol) of the straight code back from the bent one: (strength, recovery)."""
    lo, hi, rlo, rhi, g = 0.0, None, 1.0, None, 3.0
    for _ in range(30):
        r = recovery(code, g, key)
        if abs(r - goal) <= tol:
            return g, r
        lo, rlo, hi, rhi = (g, r, hi, rhi) if r > goal else (lo, rlo, g, r)
        g = 1.4 * g if hi is None else lo + (hi - lo) * float(np.clip((rlo - goal) / (rlo - rhi), 0.2, 0.8))
    raise RuntimeError("no strength reaches the goal")
