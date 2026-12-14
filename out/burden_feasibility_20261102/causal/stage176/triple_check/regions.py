"""Checks of the descriptive claims about stage 176's maps, from out/maps.npz only."""
import sys
import numpy as np
from scipy import ndimage
m = np.load(sys.argv[1])
X = ("age", "sex", "mmse", "nfl", "ptau217")
for v in ("t1", "flair"):
    brain = m[f"mask_{v}"] > 0
    depth = ndimage.distance_transform_edt(brain)  # voxels (2 mm) to the mask's edge
    ref = m[f"ref_C_{v}"].astype(float)
    shell = brain & (depth <= 2)
    deep = brain & (depth > 8)
    dark = brain & (ref < np.percentile(ref[brain], 5))
    vent = dark & deep
    print(f"== {v}: brain {brain.sum()}, shell (<=4 mm from edge) {shell.sum()}, ventricle-like (darkest 5%, >16 mm deep) {vent.sum()}")
    print("   region means in units of the map's RMS over the brain: shell / ventricle-like / other deep")
    rms_age = None
    for x in X:
        for kind in ("vox", "dec_C", "dec_A"):
            a = m[f"{kind}_{x}_{v}"].astype(float)
            rms = np.sqrt((a[brain] ** 2).mean())
            if x == "age" and kind == "vox":
                rms_age = rms
            other = deep & ~vent
            print(f"   {x:8s} {kind:5s} rms {rms:.4f} ({rms / rms_age if rms_age else float('nan'):.2f} of age's image map)"
                  f" | shell {a[shell].mean() / rms:+.2f} (neg {np.mean(a[shell] < 0):.0%})"
                  f" | ventricle-like {a[vent].mean() / rms:+.2f} | other deep {a[other].mean() / rms:+.2f}")
    print("   null SD medians over the brain: voxel vs decoded (C, A)")
    for x in X:
        vs = np.median(m[f"voxsd_{x}_{v}"].astype(float)[brain])
        cs = np.median(m[f"decsd_C_{x}_{v}"].astype(float)[brain]); as_ = np.median(m[f"decsd_A_{x}_{v}"].astype(float)[brain])
        print(f"   {x:8s} voxel {vs:.4f}  C {cs:.4f} ({cs / vs:.2f})  A {as_:.4f} ({as_ / vs:.2f})")
    lo, hi = np.percentile(ref[brain], [1, 99])
    for x in X:
        d = np.abs(m[f"dec_C_{x}_{v}"].astype(float)[brain])
        print(f"   before/after {x:8s}: max |shift| {d.max() / (hi - lo):.1%} of the grey range, 99th pct {np.percentile(d, 99) / (hi - lo):.1%}")
