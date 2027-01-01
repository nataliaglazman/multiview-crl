"""Stage 355: why do some voxels count as brain in only one of the two banks? Counts only; reads the banks, changes nothing.   python why355.py --adni A --place PLACE.json"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import spots355 as P
import window330 as W


def one(job):
    fine, coarse, rows, voxels = job
    ones, twos, balls, first, out = np.load(fine, mmap_mode="r"), np.load(coarse, mmap_mode="r"), P.balls_of(voxels), P.corners(voxels), []
    spots = np.zeros((96,) * 3, bool)
    for k, c in enumerate(first):
        spots[tuple(slice(i, i + P.SIDE) for i in c)] |= P.eight(balls[k]) > 0
    for r in rows:
        x, z, row = np.asarray(ones[r], dtype=np.float32), np.asarray(twos[r], dtype=np.float32), []
        blocks = lambda y: np.roll(y, tuple(-o for o in W.OFFSETS), axis=(0, 1, 2)).reshape(96, 2, 96, 2, 96, 2).sum((1, 3, 5))
        lone = P.brain_of(x) & (x == 0)
        for fill in (True, False):  # a 0 among six brain voxels: counted as brain (the check's rule), or not
            count = blocks((lone | (x != 0) if fill else x != 0).astype(np.float32))
            mean, brain = blocks(x) / np.maximum(count, 1), count >= 4
            both = brain & (z != 0)
            a, b = np.polyfit(mean[both].astype(np.float64), z[both].astype(np.float64), 1)
            error = np.abs(a * mean + b - z)
            other = brain != (P.brain_of(z) if fill else z != 0)
            row += [int(other.sum()), int((other & spots).sum()), float(error[both & spots].max()), float(error[both].max()), int((error[both] > 0.01).sum())]
        out.append([int(lone.sum()), int((P.brain_of(z) & (z == 0)).sum()), *row])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--place", type=Path, required=True)
    a = p.parse_args()
    voxels = json.loads(a.place.read_text())["voxels"]
    for view in P.VIEWS:
        jobs = [(str(a.adni / f"bank_n4_192/{s}_{view}.npy"), str(a.adni / f"bank_n4_96/{s}_{view}.npy"), c, voxels) for s in P.SPLITS
                for c in np.array_split(np.arange(len(np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True))), 32)]
        with Pool(16) as pool:
            x = np.array([r for part in pool.imap(one, jobs) for r in part])
        print(f"{view}: zeros among six brain voxels: {x[:, 0].sum():.0f} at 1 mm (in {(x[:, 0] > 0).sum()} scans, at most {x[:, 0].max():.0f} in one), {x[:, 1].sum():.0f} at 2 mm")
        for k, name in ((2, "counted as brain"), (7, "not counted as brain")):
            print(f"  {name}: brain in one bank only {x[:, k].sum():.0f} voxels (in {(x[:, k] > 0).sum()} scans), at the spots {x[:, k + 1].sum():.0f}; largest rebuild error at the spots {x[:, k + 2].max():.4f},"
                  f" in the brain {x[:, k + 3].max():.4f}; voxels off by more than .01: {x[:, k + 4].sum():.0f}")
    print("WHY DONE")
