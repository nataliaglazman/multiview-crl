"""Stage 326, before the rules (no training, no label of any feature used to place a region): how do sets of regions fixed in
advance fall on a small feature? (1) For every place in the brain: a ball of 3.5 voxels' radius (179 voxels; the faint
spot changes 125 at the median), the largest share of it that one region holds. (2) For the spot itself: the share of the
scans' squared change (bank _s302a minus the main bank, 200 test subjects) in each region. Both for stage 151's 16
geometric regions and for its 32, both made on 7 Dec 2026 from voxel positions alone. From the study folder:
    python causal/stage326/place326.py > causal/stage326/sizing/place.txt
"""

from pathlib import Path

import numpy as np
from scipy.ndimage import convolve

D = Path(__file__).resolve().parents[2]
SETS = {16: np.load(D / "causal/stage151/parcels.npz")["geometric"], 32: np.load(D / "causal/stage151/parcels_k32.npz")["geometric"]}
PLACE = (35, 38, 38)
g = np.arange(-4, 5)
ball = (sum(np.meshgrid(g**2, g**2, g**2)) <= 3.5**2).astype(float)
main, rung = D / "bank_causal_nofield_fixedpos", D / "bank_causal_nofield_fixedpos_s302a"
a, b = (np.load(p / "test_flair.npy", mmap_mode="r")[::5].astype(np.float64) for p in (main, rung))
change = np.square(b - a).reshape(len(a), -1)
for n, lab in SETS.items():
    share = np.stack([np.rint(convolve((lab == k).astype(float), ball, mode="constant")) for k in range(n)]) / ball.sum()
    inside = share.sum(0) > 0.999
    best = share.max(0)
    v = best[inside]
    print(f"{n} regions ({min(np.bincount(lab[lab >= 0]))}-{max(np.bincount(lab[lab >= 0]))} voxels), {inside.sum()} places: the best region holds {np.median(v):.2f} of the ball "
          f"at the median place, at least .99 at {np.mean(v >= 0.99):.0%} of places and at most .60 at {np.mean(v <= 0.6):.0%}; "
          f"at the spot's place {best[PLACE]:.2f}, lower than at {np.mean(v > best[PLACE]):.0%} of places")
    part = np.stack([change[:, lab.ravel() == k].sum(1) for k in range(n)], 1) / change.sum(1, keepdims=True)
    for k in np.argsort(-part.mean(0))[:4]:
        s = part[:, k]
        if s.mean() > 0.0005:
            print(f"   the spot in region {k:2d}: mean share {s.mean():.3f}, smallest {s.min():.2f}, largest {s.max():.2f}; at least .99 of it in {np.mean(s >= 0.99):.0%} of people, .90 in {np.mean(s >= 0.9):.0%}")
