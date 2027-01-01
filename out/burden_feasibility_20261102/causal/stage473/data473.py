"""Inputs shared by the three tests. No individual-level files written."""

import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage471"))
# The next imports use the paths registered by the saved experiment.
import look471 as L  # noqa: E402
import warm  # noqa: E402,F401  # resolve before prep439 changes the module search path
import score439 as S  # noqa: E402
import all371 as X  # noqa: E402
import code_to_code as T  # noqa: E402

MODELS = {"big": "o", "small": "k", "auto": "j"}
NETS = [(k, s) for k in MODELS for s in L.SEEDS]
MAIN = {"motion": 1, "scanner": 8}
KS, NR, SPLITS = (1, 2, 4, 8, 16), 32, 5


def people():
    p, at, rows = S.scans()
    held, y = p["held"], p["y"].astype(float)
    assert y.shape == (982, 253) and held.sum() == 272 and np.array_equal(p["names"], X.NAMES)
    assert np.max(abs(y[~held].std(0) - 1)) < 1e-7
    # The 253 stored values are already standardized on the 710.
    v = np.linalg.svd(y[~held], full_matrices=False)[2][:5].T
    own = y - (y @ v) @ v.T
    group = json.loads((HERE.parent / "stage418/groups419.json").read_text())["groups"]["faint"]
    faint = np.isin(X.NAMES, group)
    assert faint.sum() == 64
    w = {"all": X.weights(X.COUNTS), "faint": faint / 64}
    folds = [(np.setdiff1d(np.arange(len(y)), h), h) for h in T.fold_list(len(y))]
    return held, np.hstack([y, own]), w, folds, at, rows


def encode(at, rows):
    import torch

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    codes = {n: {} for n in NETS}
    for view in L.VIEWS:
        bank = np.load(L.L / f"scan_{view}.npy", mmap_mode="r")
        nets = {n: L.network(*n, view).cuda() for n in NETS}
        files = [r["file"] for r in rows if r["view"] == view]
        for population, size in (("adni", len(at)), ("public", len(files))):
            for n in NETS:
                codes[n][population, view] = np.empty((size, 512), dtype=float)
            with torch.no_grad():
                for i in range(0, size, 16):
                    j = slice(i, min(i + 16, size))
                    if population == "adni":
                        x = np.asarray(bank[at[j]], np.float32)
                    else:
                        x = np.stack([np.load(f)["x"].astype(np.float32) for f in files[j]])
                    x = torch.from_numpy(x).cuda()[:, None]
                    for n, net in nets.items():
                        codes[n][population, view][j] = net(x).cpu().numpy()
            assert all(np.isfinite(c[population, view]).all() for c in codes.values())
            print("Encoded", view, population, size, "for 9 networks", flush=True)
        del nets, net
    torch.cuda.empty_cache()
    return codes


def design(c, rows, held, task):
    """Differences grouped by person and scanner pair. Motion has a single pair."""
    views = L.VIEWS[:1] if task == "motion" else L.VIEWS
    x = np.hstack([c["adni", v] for v in views])
    sd = x[~held].std(0) + 1e-9
    z = (x - x[~held].mean(0)) / sd
    if task == "motion":
        at = S.index(rows, "t1")
        who = sorted(
            s for a, s, b, r in at if (a, b, r) == ("B", "standard", "1") and ("B", s, "headmotion2", "1") in at
        )
        a = c["public", "t1"]
        delta = np.stack([a[at["B", s, "headmotion2", "1"]] - a[at["B", s, "standard", "1"]] for s in who])
        assert len(who) == 147
        return x, z, delta / sd, np.arange(len(who)), np.zeros(len(who), int)
    keys, i, j = S.both(rows)
    a = np.hstack([c["public", "t1"][i], c["public", "flair"][j]])
    at = {(s, b): n for n, (_, s, b, r) in enumerate(keys) if r == "1"}
    who, sites = sorted({s for s, b in at}), sorted({b for s, b in at})
    ii, jj, delta = [], [], []
    for n, s in enumerate(who):
        for m, (b, d) in enumerate(combinations(sites, 2)):
            if (s, b) in at and (s, d) in at:
                ii.append(n)
                jj.append(m)
                delta.append(a[at[s, d]] - a[at[s, b]])
    assert len(who) == 20 and len(sites) == 8 and np.all(np.bincount(ii) == 15)
    return x, z, np.stack(delta) / sd, np.array(ii), np.array(jj)


def basis(delta, draw=None):
    """Interleave the two views' directions so every prefix removes k per view."""
    blocks = np.split(delta, delta.shape[1] // 512, axis=1)
    q = np.zeros((delta.shape[1], len(blocks) * max(KS)))
    for i, a in enumerate(blocks):
        if draw is None:
            _, s, vt = np.linalg.svd(a, full_matrices=False)
            assert s[15] > s[0] * 1e-9
            v = vt[:16].T
        else:
            rng = np.random.default_rng([473, draw, i])
            v = np.linalg.qr(rng.normal(size=(512, 16)))[0]
        q[512 * i : 512 * (i + 1), i :: len(blocks)] = v
    assert np.max(abs(q.T @ q - np.eye(q.shape[1]))) < 1e-10
    return q


def scores(y, pred, w, boot=None):
    """Weighted R². Optional paired resamples of held people by multiplicity."""
    if boot is None:
        mse = np.square(y - pred).mean(0)
        var = y.var(0)
    else:
        mse = boot @ np.square(y - pred)
        var = boot @ (y * y) - (boot @ y) ** 2
    r = 1 - mse / var
    return np.stack([r[..., :253] @ w["all"], r[..., 253:] @ w["all"], r[..., 253:] @ w["faint"]], axis=-1)


def resamples(n):
    rng = np.random.default_rng([473, n])
    return rng.multinomial(n, np.full(n, 1 / n), 1000) / n
