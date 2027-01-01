"""Stage 343: the reads again, written apart from spots343.py: from the bank's own scans, with its own planting and blurring, and a plain ridge on the average cube.

  python recount343.py PLACE.json READ.json --adni A [--procs 16]
"""

import argparse
import csv
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

GRID = (-1, 0, -1)  # a 2 mm block starts at 1 mm voxel 2i + this


def patches(job):
    """An 11 mm cube around every spot, for some people."""
    path, rows, spots = job
    scans = np.load(path, mmap_mode="r")
    out = np.empty((len(rows), len(spots), 11, 11, 11))
    for i, r in enumerate(rows):
        for j, (a, b, c) in enumerate(spots):
            out[i, j] = np.asarray(scans[r, a - 5 : a + 6])[:, b - 5 : b + 6, c - 5 : c + 6]
    return out


def ball(steps=30):
    """Share of each voxel of an 11 mm cube inside a 3 mm ball at its centre."""
    out, t = np.zeros((11, 11, 11)), (np.arange(steps) + 0.5) / steps - 0.5
    for i, j, k in np.ndindex(5, 5, 5):
        d = np.add.outer(np.add.outer((i - 2 + t) ** 2, (j - 2 + t) ** 2), (k - 2 + t) ** 2)
        out[i + 3, j + 3, k + 3] = (d <= 2.25).mean()
    return out


def middle(x, spot, blur):
    """The 9 mm cube, as it is or with every 2 mm block replaced by the mean of its brain voxels."""
    if not blur:
        return x[:, 1:10, 1:10, 1:10]
    start = [1 if (s - 4 - g) % 2 == 0 else 0 for s, g in zip(spot, GRID)]
    y = x[:, start[0] : start[0] + 10, start[1] : start[1] + 10, start[2] : start[2] + 10]
    total, brain = np.zeros((len(x), 5, 5, 5)), np.zeros((len(x), 5, 5, 5))
    for i, j, k in np.ndindex(2, 2, 2):
        part = y[:, i::2, j::2, k::2]
        total += part
        brain += part != 0
    mean = np.where(brain >= 4, total / np.maximum(brain, 1), 0)
    big = np.zeros_like(y)
    for i, j, k in np.ndindex(2, 2, 2):
        big[:, i::2, j::2, k::2] = mean
    a = [1 - s for s in start]
    return big[:, a[0] : a[0] + 9, a[1] : a[1] + 9, a[2] : a[2] + 9]


def predict(f, z, y, t, s, strength):
    q = np.linalg.qr(z[t])[0]
    ft, yt = f[t] - q @ (q.T @ f[t]), y[t] - q @ (q.T @ y[t])
    w = np.linalg.solve(ft.T @ ft + strength * np.eye(f.shape[1]), ft.T @ yt)
    return f[s] @ w + z[s] @ np.linalg.lstsq(z[t], y[t] - f[t] @ w, rcond=None)[0]


def ridge_r2(f, z, y, n):
    f = f - f[:n].mean(0)
    size = (f[:n] ** 2).sum() / n
    fold = np.arange(n) % 5
    tries = []
    for s in np.logspace(-4, 2, 13):
        tries.append((sum(((y[:n][fold == k] - predict(f, z, y, np.flatnonzero(fold != k), np.flatnonzero(fold == k), s * size)) ** 2).sum() for k in range(5)), s))
    p = predict(f, z, y, np.arange(n), np.arange(n, len(y)), min(tries)[1] * size)
    return 1 - ((y[n:] - p) ** 2).sum() / ((y[n:] - y[n:].mean()) ** 2).sum()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("place", type=Path)
    a.add_argument("read", type=Path)
    a.add_argument("--adni", type=Path, required=True)
    a.add_argument("--procs", type=int, default=16)
    a = a.parse_args()
    spot, job = json.loads(a.place.read_text()), json.loads(a.read.read_text())
    ml = {r["subject"]: float(r["mask_ml_t1"]) for r in csv.DictReader(open(a.adni / "bank_n4_64/manifest.csv"))}
    ids = [np.load(a.adni / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    n, volume = len(ids[0]), np.array([ml[i] for i in np.concatenate(ids)])
    own = np.random.default_rng(343).standard_normal(len(volume))
    volume, own = [(x - x[:n].mean()) / x[:n].std() for x in (volume, own)]
    value = 0.6 * volume + 0.8 * own
    value = (value - value[:n].mean()) / value[:n].std()
    amount = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in value])
    z, shape, gaps = np.column_stack([np.ones(len(own)), volume]), ball(), []
    for view, sign in (("t1", -1), ("flair", 1)):
        with Pool(a.procs) as pool:
            jobs = [(str(a.adni / f"bank_n4_192/{s}_{view}.npy"), c, spot["voxels"]) for s, i in zip(("train", "val", "test"), ids) for c in np.array_split(np.arange(len(i)), a.procs)]
            x = np.concatenate(pool.map(patches, jobs))
        for count in (0, 1, 2, 4, 6, 8):
            for blur in (False, True):
                cubes = []
                for j, v in enumerate(spot["voxels"][: count or 8]):
                    here = x[:, j] + (sign * spot[view][1] * amount[:, None, None, None] * shape if count else 0)
                    cubes.append(middle(here, v, blur).reshape(len(x), -1))
                name = f"{view}; {'blurred' if blur else 'sharp'}; {count}"
                mine, theirs = ridge_r2(np.mean(cubes, 0), z, own, n), job["reads"][name]["r2"][0]
                gaps.append((abs(mine - theirs), name))
                print(f"{name}: recount {mine:.3f}, the job {theirs:.3f}", flush=True)
    print("largest distance: %.3f (%s)" % max(gaps))


if __name__ == "__main__":
    main()
