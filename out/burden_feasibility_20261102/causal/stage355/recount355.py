"""Stage 355: the check's reads again, written apart from spots355.py: the spots drawn into the 1 mm scans themselves, their own averaging and scaling to 2 mm, and the same reader
written another way (one system of equations with brain volume and the mean as free terms).

  python recount355.py PLACE.json READ.json DRAW_DIR --adni A [--procs 16]

Also compares every drawn voxel with the main program's. Group results only.
"""

import argparse
import csv
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve

COUNTS, START = (0, 4, 8, 16, 32), (-1, 0, -1)  # a 2 mm voxel i holds the 1 mm voxels 2i + start and the next one
BLENDS = [(1, 0, 0), (0.5, 0.5, 0), (0, 1, 0), (0.9, 0, 0.1), (0, 0.9, 0.1), (0.45, 0.45, 0.1)]  # the mean cube, each cube, the whole brain
RIDGES = [10 ** (k / 2) for k in range(-8, 5)]
C = {}  # what the workers share


def ball(steps=20):
    """{(i, j, k): share} of the voxels around the middle one inside a ball 8 mm wide."""
    t, out = (np.arange(steps) + 0.5) / steps - 0.5, {}
    for i, j, k in np.ndindex(9, 9, 9):
        inside = np.add.outer(np.add.outer((i - 4 + t) ** 2, (j - 4 + t) ** 2), (k - 4 + t) ** 2) <= 16
        if inside.any():
            out[i - 4, j - 4, k - 4] = inside.mean()
    return out


def halve(x, brain):
    """2 mm voxels: the mean of their brain voxels, and which hold at least 4."""
    total, count = 0, 0
    for i, j, k in np.ndindex(2, 2, 2):
        index = [np.arange(96) * 2 + s + o for s, o in zip(START, (i, j, k))]
        index = np.ix_(*[np.where(v < 0, 191, v) for v in index])
        total, count = total + x[index], count + brain[index]
    return total / np.maximum(count, 1), count >= 4


def with_lone_zeros(x):
    brain = x != 0
    for i, j, k in np.argwhere(~brain[1:-1, 1:-1, 1:-1] & brain[2:, 1:-1, 1:-1] & brain[:-2, 1:-1, 1:-1]) + 1:
        if x[i, j - 1, k] and x[i, j + 1, k] and x[i, j, k - 1] and x[i, j, k + 1]:
            brain[i, j, k] = True
    return brain


def one(job):
    """One scan at 2 mm at the voxels wanted: the bank's own; with 4, 8, 16 and 32 spots in the cubes, as a bank would store it (the bank's scan, plus what the spots drawn at
    1 mm change in the averaged scan, in 16 bits); and with 32 spots rebuilt from the 1 mm scan alone, unrounded."""
    split, view, row, strength = job
    fine = np.asarray(np.load(C["adni"] / f"bank_n4_192/{split}_{view}.npy", mmap_mode="r")[row]).astype(np.float64)
    coarse = np.asarray(np.load(C["adni"] / f"bank_n4_96/{split}_{view}.npy", mmap_mode="r")[row]).astype(np.float64)
    brain = with_lone_zeros(fine)
    mean, holds = halve(fine, brain)
    u, w = mean[holds], coarse[holds]
    slope = ((u - u.mean()) * (w - w.mean())).sum() / ((u - u.mean()) ** 2).sum()
    level = w.mean() - slope * u.mean()
    out, x = [coarse.ravel()[C["cells"]].astype(np.float32)], fine.copy()
    for k, place in enumerate(C["voxels"], 1):
        for step, share in C["ball"].items():
            at = tuple(p + s for p, s in zip(place, step))
            if brain[at]:
                x[at] += strength * share
        if k in COUNTS:
            new = halve(x, brain)[0]
            stored = np.where(holds, coarse + slope * (new - mean), coarse).astype(np.float16)
            out.append(stored.ravel()[C["cells"]][C["near"]].astype(np.float32))
    return [*out, np.where(holds, slope * new + level, 0).ravel()[C["cells"]][C["near"]].astype(np.float32)]


def gram(f, n):
    f = f - f[:n].mean(0)
    k = f @ f[:n].T
    return (k / (np.trace(k[:n]) / n)).astype(np.float64)


def solve(k, z, y, fit, ask, ridge):
    m, q = len(fit), z.shape[1]
    left = np.zeros((m + q, m + q))
    left[:m, :m], left[:m, m:], left[m:, :m] = k[np.ix_(fit, fit)] + ridge * np.eye(m), z[fit], z[fit].T
    w = lu_solve(lu_factor(left), np.concatenate([y[fit], np.zeros(q)]))
    return k[np.ix_(ask, fit)] @ w[:m] + z[ask] @ w[m:]


def score(grams, z, y, n):
    held, tries = np.array_split(np.random.default_rng(0).permutation(n), 5), []
    for blend in BLENDS:
        k = sum(b * g for b, g in zip(blend, grams) if b)
        for ridge in RIDGES:
            tries.append((sum(((y[h] - solve(k, z, y, np.setdiff1d(np.arange(n), h), h, ridge)) ** 2).sum() for h in held), blend, ridge))
    _, blend, ridge = min(tries, key=lambda t: t[0])
    k = sum(b * g for b, g in zip(blend, grams) if b)
    p, t = solve(k, z, y, np.arange(n), np.arange(n, len(y)), ridge), y[n:]
    return 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()


def main():
    a = argparse.ArgumentParser()
    for name in ("place", "read", "draw"):
        a.add_argument(name, type=Path)
    a.add_argument("--adni", type=Path, required=True)
    a.add_argument("--procs", type=int, default=16)
    a = a.parse_args()
    spot, job = json.loads(a.place.read_text()), json.loads(a.read.read_text())
    for i, p in enumerate(spot["voxels"]):
        if any(math.dist(p, q) < 10 for q in spot["voxels"][:i]):
            raise SystemExit("two places are closer than 10 mm")
    ml = {r["subject"]: float(r["mask_ml_t1"]) for r in csv.DictReader(open(a.adni / "bank_n4_64/manifest.csv"))}
    ids = {s: np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")}
    n, volume = len(ids["train"]), np.array([ml[i] for s in ids for i in ids[s]])
    own = np.random.default_rng(355).standard_normal(len(volume))
    volume, own = [(x - x[:n].mean()) / x[:n].std() for x in (volume, own)]
    value = 0.6 * volume + 0.8 * own
    value = (value - value[:n].mean()) / value[:n].std()
    amount = [0.5 * math.erfc(-v / math.sqrt(2)) for v in value]
    z = np.column_stack([np.ones(len(own)), volume])
    first = [[(p - s) // 2 - 3 for p, s in zip(place, START)] for place in spot["voxels"]]
    cubes = np.array([[np.ravel_multi_index((c[0] + i, c[1] + j, c[2] + k), (96,) * 3) for i, j, k in np.ndindex(7, 7, 7)] for c in first])
    gaps, far = [], {}
    for view, sign in (("t1", -1), ("flair", 1)):
        some = np.zeros(96**3, bool)
        some[cubes.ravel()] = True
        for s in ids:
            for scan in np.load(a.adni / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r"):
                some |= np.asarray(scan).ravel() != 0
        cells = np.flatnonzero(some)
        where = np.full(96**3, -1)
        where[cells] = np.arange(len(cells))
        near = where[np.unique(cubes)]  # columns that a cube holds
        C.update(adni=a.adni, voxels=spot["voxels"], ball=ball(), cells=cells, near=near)
        people = [(s, view, r) for s in ids for r in range(len(ids[s]))]
        with Pool(a.procs) as pool:
            got = pool.map(one, [(*who, sign * spot[view][1] * p) for who, p in zip(people, amount)], chunksize=4)
        x = np.array([g[0] for g in got])
        clean = x[:, near].copy()
        for i, count in enumerate(COUNTS):
            x[:, near] = clean if not count else np.array([g[i] for g in got])
            look = x[:, where[cubes[: count or 32]]].astype(np.float64)  # people x places x 343
            if count == 32:
                theirs = np.load(a.draw / f"cubes_{view}.npy").reshape(len(x), 32, -1)
                rebuilt = x.copy()
                rebuilt[:, near] = np.array([g[-1] for g in got])
                far[view] = float(np.abs(rebuilt[:, where[cubes]] - theirs).max())
            mine = score([gram(look.mean(1), n), gram(look.reshape(len(x), -1), n), gram(x, n)], z, own, n)
            was = job["reads"][f"{view}; {count}"]["r2"][0]
            gaps.append(abs(mine - was))
            print(f"{view}; {count}: recount {mine:.4f}, the check {was:.4f}", flush=True)
    print("largest distance of a voxel in the cubes: " + ", ".join(f"{v} {d:.4f}" for v, d in far.items()) + f"; of a read: {max(gaps):.5f}")
    print("RECOUNT AGREES" if max(gaps) <= 1e-3 and max(far.values()) <= 0.01 else "RECOUNT DISAGREES")


if __name__ == "__main__":
    main()
