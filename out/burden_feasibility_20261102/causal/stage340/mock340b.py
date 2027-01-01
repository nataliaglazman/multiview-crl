"""Stage 340: made-up scans to try spot340.py on.   python mock340.py ADNI   (then cut with window330.py)"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

import spot340 as S

root = Path(sys.argv[1])
(root / "bank_n4_192").mkdir(parents=True)
(root / "bank_n4_64").mkdir()
g = np.mgrid[:192, :192, :192] - 96
r = np.sqrt((g[0] / 78) ** 2 + (g[1] / 90) ** 2 + (g[2] / 75) ** 2)
draw, rows = np.random.default_rng(5), []
b = S.ball()
for split, n in (("train", 110), ("val", 25), ("test", 25)):
    ids = [f"{split}{i}" for i in range(n)]
    np.save(root / f"bank_n4_192/{split}_ids.npy", np.array(ids))
    out = {v: np.lib.format.open_memmap(root / f"bank_n4_192/{split}_{v}.npy", mode="w+", dtype=np.float16, shape=(n, 192, 192, 192)) for v in ("t1", "flair")}
    for i in range(n):
        size = 1 + 0.04 * draw.standard_normal()
        brain, white = r < size, r < 0.8 * size
        rows.append((ids[i], 1e3 * size**3))
        for v, w, k in (("t1", 1.0, -0.6), ("flair", -0.4, 1.0)):
            x = np.where(white, w, np.where(r < 0.9 * size, 0.0 if v == "t1" else 0.8, -1.5)) + 0.12 * nd.gaussian_filter(draw.standard_normal(r.shape).astype("f4"), 0.5) / 0.3
            for at in np.random.default_rng([i, n]).integers(-35, 36, size=(6, 3)) + 96 + (v == "flair") * np.random.default_rng([i, n, 1]).integers(-1, 2, size=3):
                x[tuple(slice(a - 2, a + 3) for a in at)] += k * b
            out[v][i] = np.where(brain, x, 0)
with open(root / "bank_n4_64/manifest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["subject", "mask_ml_t1"]); w.writerows(rows)
