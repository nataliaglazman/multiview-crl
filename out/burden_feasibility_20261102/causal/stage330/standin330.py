"""Stage 330's made-up scans (no real person): a 1 mm bank and the 2 mm bank its scans would give, on the real banks' grids.

    python standin330.py FOLDER [TRAIN VAL TEST]        writes FOLDER/bank_n4_192 and FOLDER/bank_n4_96

Each person has smooth random anatomy shared by both scans, detail of one 1 mm voxel shared by both, and noise of its own,
inside a head that covers every region but its edge."""
import json
import sys
from pathlib import Path

import numpy as np
import window330 as W

SMOOTH = 12  # voxels a side of one smooth patch, before blending


def head():
    """An ellipsoid of 1 mm voxels a little smaller than the regions' domain."""
    domain = W.to_1mm(np.load(W.HERE / "maps330.npz")["GEO16"] >= 0)
    box = W.box_of(domain)
    axes = np.ogrid[tuple(slice(0, n) for n in domain.shape)]
    middle = [(s.start + s.stop - 1) / 2 for s in box]
    return sum(((x - m) / ((s.stop - s.start) / 2 * 0.98)) ** 2 for x, m, s in zip(axes, middle, box)) <= 1


def smooth(rng, n=192):
    k = n // SMOOTH + 1
    x = rng.standard_normal((k, k, k)).astype(np.float32)
    for axis in range(3):  # linear blending between the patches
        t = np.arange(n) / SMOOTH
        i, f = t.astype(int), (t % 1).astype(np.float32)
        shape = [1, 1, 1]
        shape[axis] = n
        f = f.reshape(shape)
        x = x.take(i, axis) * (1 - f) + x.take(np.minimum(i + 1, k - 1), axis) * f
    return x


def zscore(x, brain):
    v = x[brain]
    return np.where(brain, (x - v.mean()) / v.std(), 0).astype(np.float16)


def main():
    root = Path(sys.argv[1])
    counts = dict(zip(("train", "val", "test"), map(int, sys.argv[2:5] or (72, 34, 34))))
    brain, rng = head(), np.random.default_rng(330)
    back = tuple(-o for o in W.OFFSETS)
    number = 0
    for name in ("bank_n4_192", "bank_n4_96"):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "bank_meta.json").write_text(json.dumps({"made": "standin330.py"}))
    for split, n in counts.items():
        files = {(name, view): np.lib.format.open_memmap(root / name / f"{split}_{view}.npy", "w+", np.float16, (n, r, r, r))
                 for name, r in (("bank_n4_192", 192), ("bank_n4_96", 96)) for view in ("t1", "flair")}
        for i in range(n):
            shared, fine = smooth(rng), rng.standard_normal((192,) * 3, dtype=np.float32)
            for view, sign in (("t1", 1), ("flair", -1)):
                x = zscore(sign * shared + 0.5 * fine + 0.3 * rng.standard_normal((192,) * 3, dtype=np.float32), brain)
                means = W.block_means(np.roll(x, back, axis=(0, 1, 2)))
                files["bank_n4_192", view][i], files["bank_n4_96", view][i] = x, zscore(means, means != 0)
        for f in files.values():
            f.flush()
        ids = np.array([f"made-up-{number + i:04d}" for i in range(n)], dtype=object)
        number += n
        for name in ("bank_n4_192", "bank_n4_96"):
            np.save(root / name / f"{split}_ids.npy", ids)
    print("STANDIN", counts, "head of", int(brain.sum()), "voxels")


if __name__ == "__main__":
    main()
