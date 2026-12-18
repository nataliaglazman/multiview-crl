"""Described, after the verdict (17 Dec): is the caudate cut up by stage 212's box borders more than the other deep grey
structures? Majority maps of 240 segmentations (stage 156's crops.py: same files, grid and rule), each structure's
share per box and per 64-parcel. Aggregate only.   python caudate254.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / f"stage{k}") for k in (156, 234, 227, 223, 218, 214, 213, 212)] + [str(HERE.parent.parent), str(HERE.parents[3])]
import crops as CR  # noqa: E402
import score234 as S4  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

names = CR.atlas()
want = ("Thalamus", "Caudate", "Putamen", "Pallidum")
sets = {n: [i] for i, n in names.items() if any(w in n for w in want)}
paths = sorted(CR.SEGS.glob("*/*_seg.nii.gz"))
paths = [paths[i] for i in np.random.default_rng(254).choice(len(paths), 240, replace=False)]
parts = Parallel(n_jobs=6)(delayed(CR.counts_of)(c.tolist(), sets) for c in np.array_split(np.array(paths, object), 12))
q = np.load(HERE.parent / "stage212/run/parcels212.npz")
labels, domain = q["GEO256"].astype(int), q["domain"].astype(bool)
values, levels = S4.pyramid(labels, domain)
parent = dict(zip(values.tolist(), levels[64].tolist()))
for n in sorted(sets, key=lambda x: (x.split()[-1], x)):
    m = CR.to_bank((sum(p[n].astype(float) for p in parts) / len(paths) >= 0.5).astype(np.float32)) >= 0.5
    inside = labels[m & domain]
    b, c = np.unique(inside, return_counts=True)
    o = c.argsort()[::-1]
    up = np.array([parent[v] for v in inside])
    k = np.unique(up, return_counts=True)[1]
    print(f"{n:22s} {m.sum():4d} voxels, {100 * len(inside) / m.sum():.0f}% in the boxes; largest boxes " +
          ", ".join(f"{b[i]:03d} {100 * c[i] / len(inside):.0f}%" for i in o[:4]) + f"; largest 64-parcel {100 * k.max() / len(inside):.0f}%")
