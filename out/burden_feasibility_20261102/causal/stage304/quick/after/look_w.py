"""After quick check W's result, so not a test: is lesion load's fall in the narrower contrastive codes unusual among FreeSurfer's readable
measures? Reads W's group results only.   python look_w.py RESULT.json REF.json"""
import json, sys
import numpy as np
d, ref = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
f = d["512"]["whole"]; names = f["names"]; L = names.index("ST128SV")
get = lambda w, h, c: np.array(d[w]["whole"][h][c]); seeds = lambda w, h, c: np.array(d[w]["whole"][h][c + "_seeds"])
flag = {x["name"]: x["image_readable_old"] for x in ref["freesurfer"]["whole"]["features"]}; ok = np.array([flag[x] for x in names]); assert ok.sum() == 192
print("192 readable FreeSurfer measures, both scans, change in R2 from 512 units (median of seeds)")
for c, n in (("R", "contrastive"), ("A", "autoencoder")):
    for w in ("256", "128"):
        ch = get(w, "both", c) - get("512", "both", c); k = ch[ok]
        s5, sw = seeds("512", "both", c), seeds(w, "both", c)
        pairs = (sw[:, None] - s5[None]).reshape(9, -1); down, up = (pairs < 0).all(0) & ok, (pairs > 0).all(0) & ok
        rank = int((ch[ok] < ch[L]).sum()) + 1
        print(f"{n:11s} {w}: mean {k.mean():+.3f}, middle 90% {np.percentile(k, 5):+.3f} to {np.percentile(k, 95):+.3f}, spread (SD) {k.std():.3f}; lesion load {ch[L]:+.3f}, the {rank}. largest fall of 192;"
              f" all nine seed pairs fall in {down.sum()}, rise in {up.sum()} (lesion load: {'falls' if down[L] else 'rises' if up[L] else 'mixed'})")
        o = np.argsort(np.where(ok, ch, 9))[:8]; print("             largest falls:", ", ".join(f"{names[i]} {ch[i]:+.3f} (from {get('512', 'both', c)[i]:.2f})" for i in o))
print("\nSame, one scan")
for c, n in (("R", "contrastive"), ("A", "autoencoder")):
    for w in ("256", "128"):
        ch = get(w, "one", c) - get("512", "one", c); print(f"{n:11s} {w}: mean {ch[ok].mean():+.3f}, spread {ch[ok].std():.3f}; lesion load {ch[L]:+.3f}, the {int((ch[ok] < ch[L]).sum()) + 1}. largest fall")
a, b = (get(w, "both", "R")[ok] - get("512", "both", "R")[ok] for w in ("256", "128"))
print(f"\nDo the same measures fall at both widths? contrastive: correlation of the two changes {np.corrcoef(a, b)[0, 1]:.2f} (they share the 512-unit read, which alone gives some)")
for w in ("256", "128"):
    x = get(w, "both", "R") - get("512", "both", "R"); im = get("512", "both", "image"); hi = ok & (get("512", "both", "R") > .5)
    print(f"contrastive {w}: measures read above .5 at 512 units ({hi.sum()}): mean change {x[hi].mean():+.3f}, range {x[hi].min():+.3f} to {x[hi].max():+.3f}")
