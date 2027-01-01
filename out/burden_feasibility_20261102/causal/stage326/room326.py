"""Stage 326, before the rules (no scan is written): is there still room for the spot, at the same place, when sulcal width
works at 40% strength? Tissue maps from the generator itself, sulcal amplitude x 0.4, stage 302's spot rule (full radius
0.06, target voxel (35, 38, 38), clear of the lesion). From the study folder:

    python causal/stage326/room326.py SPLIT FIRST LAST [DOSE]
"""

import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch

D = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(D), str(D.parents[1]), str(D / "causal/stage278"), str(D / "causal/stage302")]
import effect as E  # noqa: E402  (stage 278: the generator's dataset)
import spot302 as S2  # noqa: E402

torch.set_num_threads(1)
split, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dose = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
start = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ds, _ = E.dataset(split, last, {"sulcal": dose}, None)
    renderer, real, kept = ds._inner.renderer, ds._inner.renderer.render_structure, {}

    def structure(z, *a, **k):
        tissue, load = real(z, *a, **k)
        kept["load"], kept["voxel"] = S2.S.spot_load(renderer, tissue, 3.0, S2.RUNGS["a"], S2.RADIUS, S2.CENTRE)
        return tissue, load

    renderer.render_structure = structure
    places, moved = Counter(), 0
    stored = np.load(D / f"bank_causal_nofield_fixedpos/{split}_zc.npy", mmap_mode="r")
    for i in range(first, last):
        item = ds[i]
        places[tuple(int(v) for v in kept["voxel"])] += 1
        moved += bool(np.abs(np.asarray(item["gt_latents"]["z_content"], dtype=np.float32)[:9] - stored[i]).max() > 0)
print(split, first, last, f"sulcal x {dose}: places", dict(places), "| latents that differ from the main bank's:", moved, f"| {time.time() - start:.0f} s", flush=True)
