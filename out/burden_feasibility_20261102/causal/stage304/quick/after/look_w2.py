"""After quick check W's result, so not a test: when the code gets narrower, are the faint measures the ones that get worse? Visibility = what
the scan's 64 main patterns read of a measure (both scans, quick check Q). Group results only.   python look_w2.py RESULT.json REF.json"""
import json, sys
import numpy as np
from scipy.stats import rankdata
d, ref = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
names = d["512"]["whole"]["names"]; L = names.index("ST128SV")
flag = {x["name"]: x["image_readable_old"] for x in ref["freesurfer"]["whole"]["features"]}; ok = np.array([flag[x] for x in names])
get = lambda w, c: np.array(d[w]["whole"]["both"][c]); vis = get("512", "image")
rho = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
print(f"lesion load: visibility {vis[L]:.3f}, the {int((vis[ok] > vis[L]).sum()) + 1}. most visible of 192; read at 512 units by the contrastive code {get('512', 'R')[L]:.3f}, the {int((get('512', 'R')[ok] > get('512', 'R')[L]).sum()) + 1}. best read")
third = np.array_split(np.where(ok)[0][np.argsort(vis[ok])], 3)
for c, n in (("R", "contrastive"), ("A", "autoencoder")):
    for w in ("256", "128"):
        ch = get(w, c) - get("512", c)
        print(f"{n:11s} {w}: change from 512 units, faintest third {ch[third[0]].mean():+.3f}, middle {ch[third[1]].mean():+.3f}, most visible {ch[third[2]].mean():+.3f}; rank correlation of visibility and change {rho(vis[ok], ch[ok]):+.2f}")
for w in ("512", "256", "128"):
    print(f"{w} units: rank correlation of visibility and what is read, contrastive {rho(vis[ok], get(w, 'R')[ok]):.2f}, autoencoder {rho(vis[ok], get(w, 'A')[ok]):.2f}; unread share of lesion load {1 - get(w, 'R')[L]:.3f} / {1 - get(w, 'A')[L]:.3f}, cost rule at a price of .65: {.65 * (1 - get(w, 'R')[L]):.2f} / {.65 * (1 - get(w, 'A')[L]):.2f}")
