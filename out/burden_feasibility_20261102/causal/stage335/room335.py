"""Stage 335, before any scan is built: with six features hidden, does the spot still have room at the same place in every person, and does the
generator still draw the same people? (Where a lesion does not fit, it draws the person again; another anatomy could change that.) Stage 326's
room326.py with the hidden columns set to their level before the anatomy is made. No scan is written. From the repository root:

    python causal/stage335/room335.py SPLIT FIRST LAST"""

import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(D), str(D.parents[1]), str(D / "causal/stage278"), str(D / "causal/stage302")]
import effect as E  # noqa: E402
import spot302 as S2  # noqa: E402

sys.path.insert(0, str(HERE))
from levels335 import LEVELS  # noqa: E402
torch.set_num_threads(1)
split, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
start = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ds, _ = E.dataset(split, last, {"sulcal": 0.4}, None)
    renderer, real, kept = ds._inner.renderer, ds._inner.renderer.render_structure, {}

    def structure(z, *a, **k):
        real(z, *a, **k)  # as build335.py: the full anatomy decides whether the person is drawn again
        z = z.clone()
        for column, level in LEVELS:
            z[column] = level
        tissue, load = real(z, *a, **k)
        kept["load"], kept["voxel"] = S2.S.spot_load(renderer, tissue, 3.0, S2.RUNGS["a"], S2.RADIUS, S2.CENTRE)
        kept["touch"] = bool(((kept["load"] > 0) & (load.to(kept["load"].device) > 0)).any())
        return tissue, load

    renderer.render_structure = structure
    places, moved, touch = Counter(), [], 0
    stored = np.load(D / f"bank_causal_nofield_fixedpos_s326a40/{split}_zc.npy", mmap_mode="r")
    for i in range(first, last):
        item = ds[i]
        places[tuple(int(v) for v in kept["voxel"])] += 1
        touch += kept["touch"]
        if np.abs(np.asarray(item["gt_latents"]["z_content"], dtype=np.float32)[:9] - stored[i]).max() > 0:
            moved.append(i)
print(f"{split} {first}-{last}: places {dict(places)} | spot touches the lesion: {touch} | another person than stage 326's: {len(moved)} {moved[:8]} | {time.time() - start:.0f} s", flush=True)
