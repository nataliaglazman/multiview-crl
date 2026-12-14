import sys
import numpy as np
from scipy import ndimage
m = np.load(sys.argv[1])
X = ("age", "sex", "mmse", "nfl", "ptau217")
for v in ("t1", "flair"):
    brain = m[f"mask_{v}"] > 0
    depth = ndimage.distance_transform_edt(brain)
    ref = m["ref_C_t1"].astype(float)  # T1's decoded mean scan defines CSF for both views (CSF is dark in T1)
    vent = brain & (depth > 8) & (ref < np.percentile(ref[brain], 5))
    vent = ndimage.binary_opening(vent, iterations=1)
    lab, n = ndimage.label(vent)
    sizes = ndimage.sum(vent, lab, range(1, n + 1))
    vent = np.isin(lab, 1 + np.argsort(sizes)[-2:])  # the two largest pieces: the lateral ventricles
    rim = ndimage.binary_dilation(vent, iterations=2) & brain & ~vent
    shell = brain & (depth <= 2)
    rest = brain & ~rim & ~vent & ~shell
    print(f"== {v}: ventricles {vent.sum()} voxels, rim {rim.sum()}, shell {shell.sum()}, rest {rest.sum()}")
    for x in X:
        out = []
        for kind in ("vox", "dec_C", "dec_A"):
            a = m[f"{kind}_{x}_{v}"].astype(float)
            rms = np.sqrt((a[brain] ** 2).mean())
            out.append(f"{kind} rim {a[rim].mean() / rms:+.2f} ({np.mean(a[rim] < 0):.0%} neg), inside {a[vent].mean() / rms:+.2f}, shell {a[shell].mean() / rms:+.2f}, rest {a[rest].mean() / rms:+.2f}")
        print(f"  {x:8s}", " || ".join(out))
