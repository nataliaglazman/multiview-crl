"""Stage 341: when each faint factor is learned, and the counts again with stage 96's reader (scikit-learn), which shares no code with read332.py.   -> out/recheck.txt"""
import json
import warnings
from multiprocessing import Pool

import cost341 as K
import numpy as np
from cost341 import C, R, S

NAMES = [(g, s) for s in R.SETS[1:] for g in ("match", "rebuild")]


def again(what):
    g, s, f, i = what
    d = np.load(R.RUNS / f"{g}_{s}" / "run.npz")
    warnings.simplefilter("ignore")
    own = S.held_out_parts()["own"][:, [S.FACTORS.index(f)]]
    return what, min(C.reader(d["codes"][-1, i, l].astype(float), own)[0] for l in (0, 1))


if __name__ == "__main__":
    L = []
    todo = [("rebuild", "full", f) for f in ("disc", "stripes")] + [(g, s, s[:-2]) for g, s in NAMES]
    for g, s, f in todo:
        d = np.load(R.RUNS / f"{g}_{s}" / "reads.npz")
        r = d["r2"][..., S.FACTORS.index(f)].min(2)
        L.append(f"{g:8s} {s:10s} {f:8s}" + "  ".join(f"{int(t) // 1000}k {np.median(v):.2f} ({(v >= .4).sum()})" for t, v in zip(d["steps"], r) if t in (1000, 4000, 10000, 20000, 30000, 40000, 50000, 80000, 100000)))
    with Pool(8) as p:
        got = dict(p.map(again, [(*t, i) for t in todo for i in range(10)]))
    L.append("last step, another reader: median, how many of 10 hold it")
    for t in todo:
        v = np.array([got[(*t, i)] for i in range(10)])
        L.append(f"  {t[0]:8s} {t[1]:10s} {t[2]:8s} {np.median(v):.2f} ({(v >= .4).sum()})")
    (R.HERE / "out/recheck.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
