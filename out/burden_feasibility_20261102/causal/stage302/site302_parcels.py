"""Stage 302, before the rules: can one of stage 151's 16 parcels hold a whole spot in every subject? White-matter maps only.
Run: python site302_parcels.py site"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
D = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102")
sys.path[:0] = [str(D), str(D.parents[1]), str(D / "causal/stage283")]
import spot as S, bank as B
P = np.load(D / "causal/stage151/parcels.npz")["geometric"]
depth = np.zeros(P.shape, np.float32)
for p in range(16):
    depth = np.maximum(depth, distance_transform_edt(np.pad(P == p, 1))[1:-1, 1:-1, 1:-1])
W = np.load(Path(sys.argv[1]) / "white_train.npz")["white"][np.linspace(0, 1999, 300).astype(int)]  # 300 training subjects
n = len(W); spacing = 2.0 / 63; lreach = 0.1 + spacing / 2
white_depth = []; lesions = []
for j in range(n):
    white = W[j]
    box = distance_transform_edt(np.pad(white, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    white_depth.append(box.astype(np.float32))
    lesions.append(S.nearest(S.admissible(white, spacing, lreach), B.FIXED_CENTRE))
white_depth = np.array(white_depth); lesions = np.array(lesions)
gridv = np.indices(P.shape).transpose(1, 2, 3, 0).astype(np.float32)
print("lesion voxel: mean %s, range %s..%s" % (lesions.mean(0).round(1), lesions.min(0), lesions.max(0)))
for radius in (0.09, 0.06, 0.05, 0.04, 0.03):
    reach = radius + spacing / 2; need = reach / spacing + 1.4
    line = []
    for p in range(16):
        core = (P == p) & (depth >= need)
        ok = 0; common = np.ones(P.shape, bool)
        for j in range(n):
            m = (white_depth[j] > reach + 1e-7) & core
            m &= np.linalg.norm(gridv - lesions[j], axis=-1) * spacing >= lreach + reach
            ok += bool(m.any()); common &= m
        line.append((p, ok, int(common.sum()), common))
    print("radius %.2f: sphere reach %.2f voxels, centre at least %.1f voxels inside the parcel" % (radius, reach / spacing, need))
    print("   subjects with room, of %d: " % n + ", ".join("g%02d %d" % (p, ok) for p, ok, _, _ in line))
    for p, ok, c, common in line:
        if c:
            cc = np.argwhere(common); best = cc[np.argmax(depth[tuple(cc.T)])]
            print("   g%02d: %d voxels admissible in every subject; deepest %s (parcel depth %.1f)" % (p, c, best.tolist(), depth[tuple(best)]))
