"""Stage 339: the main gaps again, in plain NumPy, apart from one339.py.   python recount339.py PARTS339 PARTS328 RESULT.json"""
import json
import sys
from pathlib import Path

import numpy as np

new, old, res = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())


def bias(folder, kind, how):
    files = [np.load(f) for f in sorted(folder.glob(f"bias_{kind}_{how}_*of6.npz"))]
    way = files[0]["ways"].astype(str).tolist().index("a tenth")
    x = np.concatenate([f["bias"][:, way] for f in files], -1)
    assert x.shape[1:] == (1001, 84)
    return x.mean(-1)


for scans in ("one scan", "both scans"):
    get = lambda f, k: (bias(f, k, "T1") + bias(f, k, "FLAIR")) / 2 if scans == "one scan" else bias(f, k, "side")
    mine = get(new, "F16")
    for r in ("R1", "P1t"):
        gap = np.median(get(old, r), 0) - np.median(mine, 0)
        got = [gap[0], *np.percentile(gap[1:], [2.5, 97.5])]
        print(scans, r, np.round(got, 4), "largest distance to the job:", f"{np.abs(np.array(got) - res['bias'][f'F16; {r}; {scans}; 84 measures; a tenth']['delta']).max():.1e}")
for a, b in (("R1", "P1t"), ("F16", "R1")):
    x, y = (np.array(res["rows"][f"{k}; both scans"]) for k in (a, b))
    d = x.mean(0) - y.mean(0)
    half = 1.96 * 2 * d[1:].std()
    print("graph", a, b, np.round([d[0], d[0] - half, d[0] + half], 4), "pairs", np.round([(x[:, None, 0] - y[None, :, 0]).min(), (x[:, None, 0] - y[None, :, 0]).max()], 3))
