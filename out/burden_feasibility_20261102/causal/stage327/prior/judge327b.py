"""Stage 327, before its rules: the first rules' comparison (F against S where S reads what lasts equally well) on toy327.py's and
toy327b.py's worlds, which keep only averages: L what lasts, K what changes, C the change slope.   python judge327b.py FILE.npz ...
"people only": below 0 by the resampled people alone; otherwise the interval holds the runs' noise too (curves327.compare)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import curves327 as Q
for path in sys.argv[1:]:
    z = np.load(path); reads, stops = z["reads"].astype(float), z["stops"]; n = len(reads); print(f"{Path(path).stem}: {n} worlds; stops S {np.median(stops[:, 0]):.0f}, F {np.median(stops[:, 1]):.0f} of {reads.shape[3]} checkpoints")
    for k, name in ((0, "L"), (1, "K"), (2, "C")):
        for way in ("at the stops", "equal L") if k else ("at the stops",):
            d = []
            for w in range(n):
                x, L, st = reads[w, :, :, :, k], reads[w, :, :, :, 0], stops[w]
                stop = lambda a, i, b, j: Q.near(x[b, j], st[b][j]) - Q.near(x[a, i], st[a][i]); same = lambda a, i, b, j: Q.same_level(L[a, i], x[a, i], st[a][i], L[b, j], x[b, j], st[b][j])
                d.append(Q.compare(stop if way == "at the stops" else same, 3, st))
            p, hi, lo, people = (np.array([r[q] for r in d]) for q in ("point", "hi", "lo", "people")); print(f"   {name}, {way:12s} {p.mean():+.4f} (error over worlds {p.std(ddof=1) / n**.5:.4f}); below 0 in {np.sum(hi < 0)} of {n} (people only: {np.sum(p + 2 * people < 0)}), above 0 in {np.sum(lo > 0)}")
