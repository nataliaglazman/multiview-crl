"""Stage 355: made-up scans to try the check on.   python mock355.py ADNI   Made on the real scans' 1 mm grid, then through adni_bank.py's own steps to 1 mm and to 2 mm."""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

import adni_bank as B
import spot340 as S

SHAPE, N = (181, 217, 181), {"train": 80, "val": 20, "test": 20}
ROOT = Path(sys.argv[1])


def person(job):
    split, i = job
    draw = np.random.default_rng([355, sorted(N).index(split), i])
    g = [np.arange(n, dtype=np.float32) - n / 2 for n in SHAPE]
    r = np.sqrt((g[0] / 72)[:, None, None] ** 2 + (g[1] / 88)[None, :, None] ** 2 + (g[2] / 72)[None, None] ** 2)
    size, ball = 1 + 0.04 * draw.standard_normal(), S.ball(8.0, 4)
    places = draw.integers(-30, 31, size=(3, 3)) + [n // 2 for n in SHAPE]
    for view, white, grey, dark, lesion in (("t1", 1.0, 0.0, -1.5, -0.5), ("flair", -0.4, 0.8, -1.5, 1.2)):
        noise = nd.gaussian_filter(draw.standard_normal(SHAPE).astype("f4"), 0.5)
        x = np.where(r < 0.8 * size, white, np.where(r < 0.9 * size, grey, dark)) + 0.15 * noise / noise.std()
        for p in places:
            x[tuple(slice(a - 4, a + 5) for a in p)] += lesion * ball
        x, brain = (300 + 50 * x).astype(np.float32), r < size
        for bank, k, res in (("bank_n4_192", 1, 192), ("bank_n4_96", 2, 96)):  # adni_bank.prepare's last three steps
            y, kept = B.block_mean(x, brain, k)
            np.load(ROOT / f"{bank}/{split}_{view}.npy", mmap_mode="r+")[i] = B.standardize(B.centre_box(y, res), B.centre_box(kept, res))
    return f"{split}{i}", float(brain.sum()) / 1000


if __name__ == "__main__":
    for bank, res in (("bank_n4_192", 192), ("bank_n4_96", 96)):
        (ROOT / bank).mkdir(parents=True)
        for s, n in N.items():
            np.save(ROOT / f"{bank}/{s}_ids.npy", np.array([f"{s}{i}" for i in range(n)]))
            for v in ("t1", "flair"):
                np.lib.format.open_memmap(ROOT / f"{bank}/{s}_{v}.npy", mode="w+", dtype=np.float16, shape=(n, res, res, res)).flush()
    (ROOT / "bank_n4_64").mkdir()
    with Pool(4) as pool, open(ROOT / "bank_n4_64/manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "mask_ml_t1"])
        w.writerows(pool.map(person, [(s, i) for s, n in N.items() for i in range(n)]))
