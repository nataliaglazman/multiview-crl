"""Post hoc, descriptive (10 Dec): how much each factor still varies inside each arm's batches.
Neighbourhoods of 32 (anchor + 31 nearest) on the 1,000 test subjects' exports: arm A on the whole code (both views),
arm B on each parcel's block (both views' 8 units); standardized columns, as the trainer does. Spread = mean
within-neighbourhood variance of the standardized factor / its total variance (1 = a random batch, 0 = matched)."""
import json, sys
import numpy as np
from sklearn.neighbors import NearestNeighbors
D = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage167/exports"
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
def std(x):
    s = x.std(0); s[s == 0] = 1; return (x - x.mean(0)) / s
def spread(x, z, k=32):
    idx = NearestNeighbors(n_neighbors=k).fit(x).kneighbors(x, return_distance=False)
    return z[idx].var(1).mean(0)  # z standardized: total var 1
out = {}
for arm in "ab":
    for kind in ("untrained", "at20000", "trained"):
        rows = []
        for s in range(166, 171):
            b = np.load(f"{D}/{arm}_s{s}_{kind}.npz", allow_pickle=True)
            m = json.loads(str(b["meta"])); z = std(np.asarray(b["z_content"], float))
            e1, e2 = np.asarray(b["emb_view1"], float), np.asarray(b["emb_view2"], float)
            whole = spread(std(np.hstack([e1, e2])), z)
            per = np.median([spread(std(np.hstack([e1[:, lo:hi], e2[:, lo:hi]])), z)
                             for c, (lo, hi) in m["blocks"].items() if c not in ("g09",)], 0)
            rows.append((whole, per))
        w = np.median([r[0] for r in rows], 0); p = np.median([r[1] for r in rows], 0)
        out[f"{arm}|{kind}"] = {"whole": dict(zip(NAMES, w.round(3).tolist())), "block": dict(zip(NAMES, p.round(3).tolist()))}
        print(f"{arm} {kind:9s} whole-code nbhd: " + " ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, w)))
        print(f"{arm} {kind:9s} block nbhd:      " + " ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, p)))
json.dump(out, open("spread.json", "w"), indent=1)
