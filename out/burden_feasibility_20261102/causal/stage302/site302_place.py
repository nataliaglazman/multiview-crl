"""Stage 302, before the rules: the chosen place (radius 0.06, target (35, 38, 38)) and its 17-voxel cube, for all
3,400 subjects. Needs site/worst.npy from site302_search.py. Run: python site302_place.py site"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, label
D = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102")
sys.path[:0] = [str(D), str(D.parents[1]), str(D / "causal/stage283")]
import spot as S, bank as B
SP = Path(sys.argv[1]); spacing = 2.0 / 63; lreach = 0.1 + spacing / 2; radius = 0.06; reach = radius + spacing / 2
worst = np.load(SP / "worst.npy")[3]
lab, k = label(worst <= 1)
print("radius 0.06: voxels where every subject has room within 1 voxel:", int((worst <= 1).sum()), "in", k, "clusters; within 0:", int((worst == 0).sum()))
for c in range(1, k + 1):
    cc = np.argwhere(lab == c); print("   cluster", c, len(cc), "voxels, centre", cc.mean(0).round(1), "distance from the lesion's fixed centre %.1f" % np.linalg.norm(cc.mean(0) - np.array(B.FIXED_CENTRE)))
W = {s: np.load(SP / f"white_{s}.npz")["white"] for s in ("train", "val", "test")}
T = (35, 38, 38); P = np.load(D / "causal/stage151/parcels.npz")["geometric"]
allp, alll = [], []
for s, w in W.items():
    placed, les = [], []
    for j in range(len(w)):
        edt = distance_transform_edt(np.pad(w[j], 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
        lesion = S.nearest(np.argwhere(edt > lreach + 1e-7), B.FIXED_CENTRE)
        cells = np.argwhere(edt > reach + 1e-7)
        cells = cells[np.linalg.norm(cells - lesion, axis=1) * spacing >= lreach + reach]
        placed.append(S.nearest(cells, T)); les.append(lesion)
    placed, les = np.array(placed), np.array(les); allp.append(placed); alll.append(les)
    u, c = np.unique(placed, axis=0, return_counts=True)
    print(s, "placed centres:", "; ".join("%s x%d" % (a.tolist(), b) for a, b in zip(u, c)))
placed, les = np.concatenate(allp), np.concatenate(alll)
lo, hi = np.array(T) - 8, np.array(T) + 8
print("cube: x %d-%d, y %d-%d, z %d-%d (17 a side, %d voxels); inside the brain mask %d; by parcel:" % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], 17 ** 3, int((P[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1] >= 0).sum())),
      {("g%02d" % p): int(c) for p, c in zip(*np.unique(P[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1], return_counts=True))})
margin = np.minimum(placed - lo, hi - placed).min(1)
print("spot centre to the cube's nearest face: min %d voxels (the spot's image change reaches at most about 3.8)" % margin.min())
d = np.linalg.norm(placed - les, axis=1)
print("spot centre to the lesion's centre: min %.1f, median %.1f voxels" % (d.min(), np.median(d)))
box = np.maximum(np.maximum(lo - les, les - hi), 0); out = np.linalg.norm(box, axis=1)
print("lesion centre inside the cube: %d of %d; within 5 voxels of it (so part of the lesion shows): %d" % ((out == 0).sum(), len(les), (out <= 5).sum()))
pl = np.array([P[tuple(p)] for p in placed]); print("parcel of the spot's centre:", {("g%02d" % p): int(c) for p, c in zip(*np.unique(pl, return_counts=True))})
