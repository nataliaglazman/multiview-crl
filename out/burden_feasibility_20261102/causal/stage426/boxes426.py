"""Stage 426 (rules: RULES.md): per parcel, in its window of 96 voxels of 1 mm: the 16 boxes of the small matches (k-means on the places of the parcel's 2 mm voxels), the parcel itself, and the places 6 mm or more
from every neighbouring parcel. Places only, no scan.   python boxes426.py OUT.npz"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import KMeans

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "stage330"))
import window330 as W  # noqa: E402

REGIONS, BOXES, AWAY = ("g03", "g05", "g09", "g10"), 16, 6
domain, out = W.to_1mm(np.load(W.HERE / "maps330.npz")["GEO16"] >= 0), {}
for g in REGIONS:
    coarse, mask = W.region_mask(16, g)
    at = np.argwhere(coarse)
    label = np.full(coarse.shape, -1)
    label[tuple(at.T)] = KMeans(BOXES, n_init=3, random_state=426).fit(at).labels_
    label = np.stack([W.to_1mm(label == b) for b in range(BOXES)])
    clear = mask & (distance_transform_edt(~(domain & ~mask)) >= AWAY)
    box = W.box_of(mask)
    sides = [s.stop - s.start for s in box]
    place = tuple(slice((96 - n) // 2, (96 - n) // 2 + n) for n in sides)  # as window330.window_bank
    window = lambda x, empty: (lambda y: (y.__setitem__(place, x[box]), y)[1])(np.full((96,) * 3, empty, x.dtype))
    out[f"{g}_boxes"] = window(np.where(mask, label.argmax(0), -1).astype(np.int16), -1)
    out[f"{g}_mask"], out[f"{g}_clear"] = window(mask, False), window(clear, False)
    n = np.bincount(out[f"{g}_boxes"][out[f"{g}_mask"]])
    assert out[f"{g}_mask"].sum() == mask.sum() == n.sum() and len(n) == BOXES
    print(f"{g}: {mask.sum()} voxels, boxes of {n.min()} to {n.max()} mm3, median {int(np.median(n))}; {clear.sum() / mask.sum():.2f} of it lies {AWAY} mm or more from a neighbour", flush=True)
np.savez_compressed(sys.argv[1], **out)
