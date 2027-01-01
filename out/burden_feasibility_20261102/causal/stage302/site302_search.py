"""Stage 302, before the rules: where can a spot sit so that every subject has room near one fixed target?
White-matter maps only (white302.py). Run: python site302_search.py site 0.09,0.08,0.07,0.06,0.05"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_cdt, distance_transform_edt
D = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102")
sys.path[:0] = [str(D), str(D.parents[1]), str(D / "causal/stage283")]
import spot as S, bank as B
SP = Path(sys.argv[1]); spacing = 2.0 / 63; lreach = 0.1 + spacing / 2
W = np.concatenate([np.load(SP / f"white_{s}.npz")["white"] for s in ("train", "val", "test")]); n = len(W)
radii = [float(x) for x in sys.argv[2].split(",")]
worst = {r: np.zeros((64, 64, 64), np.int32) for r in radii}
cells_of = {r: [] for r in radii}
for j in range(n):
    white = W[j]
    edt = distance_transform_edt(np.pad(white, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    lc = np.argwhere(edt > lreach + 1e-7); lesion = S.nearest(lc, B.FIXED_CENTRE)
    for r in radii:
        reach = r + spacing / 2
        cells = np.argwhere(edt > reach + 1e-7)
        cells = cells[np.linalg.norm(cells - lesion, axis=1) * spacing >= lreach + reach]
        cells_of[r].append(cells.astype(np.int8))
        m = np.ones((64, 64, 64), bool); m[tuple(cells.T)] = False
        worst[r] = np.maximum(worst[r], distance_transform_cdt(m, metric="chessboard"))
np.save(SP / "worst.npy", np.array([worst[r] for r in radii]))
for r in radii:
    reach_v = (r + spacing / 2) / spacing; support = reach_v + 1.4
    w = worst[r]; best = np.argwhere(w == w.min())
    t = best[np.argmin(np.linalg.norm(best - best.mean(0), axis=1))]
    placed = np.array([S.nearest(c.astype(np.int64), t) for c in cells_of[r]])
    off = np.abs(placed - t).max(1)
    lo, hi = placed.min(0) - support, placed.max(0) + support
    side = int(np.ceil((hi - lo).max()))
    print("radius %.2f (support %.1f voxels): best target %s, %d voxels tie; every one of %d subjects has room within %d voxels of it (per axis); placed centres %s..%s; offsets 0: %d, 1: %d, 2: %d, 3+: %d; smallest cube holding every support: %d voxels a side (%d voxels)"
          % (r, support, t.tolist(), len(best), n, w.min(), placed.min(0).tolist(), placed.max(0).tolist(), (off == 0).sum(), (off == 1).sum(), (off == 2).sum(), (off >= 3).sum(), side, side ** 3))
