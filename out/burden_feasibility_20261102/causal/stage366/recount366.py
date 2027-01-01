"""Stage 366: the main differences once more from the saved part files, in plain NumPy, without the scorer or stage 350's code.   python recount366.py BACK"""
import json
import sys
from pathlib import Path

import numpy as np

back = Path(sys.argv[1])
said, far = json.loads((back / "result.json").read_text()), 0.0


def arm(kind, scans, way):
    """(members, 1 + resamples): the mean bias over the 84 measures."""
    each = []
    for how in ("T1", "FLAIR") if scans == "one scan" else ("side",):
        rows, names = [], []
        for i in range(6):
            with np.load(back / "parts" / f"bias_{kind}_{how}_{i}of6.npz") as d:
                rows.append(d["bias"][:, d["ways"].astype(str).tolist().index(way)])
                names += d["names"].astype(str).tolist()
        assert len(set(names)) == len(names) == 84
        each.append(np.concatenate(rows, axis=2).mean(2))
    return np.mean(each, axis=0)


for way in ("a tenth", "as now"):
    for scans in ("one scan", "both scans"):
        z = {k: np.median(arm(k, scans, way), axis=0) for k in ("E", "R", "W16", "EW", "EE", "ES", "EX")}
        for k, x in z.items():
            far = max(far, abs(x[0] - said["arms"][f"{k}; {scans}; 84 measures; {way}"]["bias"][0]))
        for key, v in said["pairs"].items():
            r, k, s, g, w = key.split("; ")
            if (s, g, w) == (scans, "84 measures", way):
                gap = z[r] - z[k]
                mine = np.r_[gap[0], np.quantile(gap[1:], [0.025, 0.975])]
                far = max(far, float(np.abs(mine - v["delta"]).max()))
                if (r, k) in (("E", "EW"), ("EE", "EW"), ("E", "EE")):
                    print(f"{way}, {scans}, {r} minus {k}: {mine[0]:+.4f} [{mine[1]:+.4f}, {mine[2]:+.4f}]; resamples above 0: {(gap[1:] > 0).mean():.3f}, at least .02: {(gap[1:] >= 0.02).mean():.3f}")
print(f"largest distance to the scorer's own numbers: {far:.1e}: {'THE SAME' if far < 1e-9 else 'NOT THE SAME'}")
