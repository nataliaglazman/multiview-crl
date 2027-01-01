"""Attempt N's jobs on one code, with made-up added numbers in place of the detail: nothing about the detail is seen."""
import os, sys, time
os.environ["SN_FEW"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, simn418 as N
rng = np.random.default_rng(0)
fake = {v: rng.normal(size=(1000, 512)) for v in N.SCANS}
N.added = lambda bank, what: {v: x[:, : int(what[1:])] for v, x in fake.items()} if what else None
import read326 as W
c = "sulcal 40%"; own = N.truth(c)[1]; f = N.CASES[c][2][8][0]
for what in ("", "t128"):
    x = N.blocks(c, f, what, "T1"); w = [y.shape[1] for y in x]
    t = time.time(); a = N.fast(W, np.hstack(x), own, w); t1 = time.time(); b = W.read(np.hstack(x), own, w)
    print("fast against read326:", np.abs(a - b).max(), f"{t1-t:.0f} s against {time.time()-t1:.0f} s", flush=True)
print(len(N.arms()), "arms in the short list")
