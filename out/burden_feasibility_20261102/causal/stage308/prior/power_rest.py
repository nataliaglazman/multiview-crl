"""The other two seeds of each plain-scan group over the same 400 studies, so that the reference values cover all five codes.   python power_rest.py PROCS"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import power as P
import numpy as np
from joblib import Parallel, delayed
if __name__ == "__main__":
    t0 = time.time(); E = {}; f = P.C.H / "power.json"; old = json.load(open(f))
    for k, ts, e in Parallel(n_jobs=int(sys.argv[1]), batch_size=1)(delayed(P.errors)(k, range(a, a + 40)) for k in ("whole_s169", "whole_s170", "region_s169", "region_s170") for a in range(0, 400, 40)): E.setdefault(k, {}).update(zip(ts, e))
    old.update({k: [v[t] for t in range(400)] for k, v in E.items()}); json.dump(old, open(f, "w"))
    M = {a: np.array([old[f"{a}_s{s}"] for s in range(166, 171)]) for a in ("whole", "region")}
    for a, m in M.items(): print(f"{a:7s} plain scans, five codes, 400 studies: bias {m.mean():+.4f}, codes {np.round(m.mean(1), 3).tolist()}, one study {np.sqrt((m**2).mean(1)).mean():.3f}")
    j = np.array([old["10|0"], old["10|1"]]); print(f"ten joined, shortcut scans, 400 studies: bias {j.mean():+.4f}, one study {np.sqrt((j**2).mean(1)).mean():.3f}")
    d, lo, hi = P.interval(M["region"], M["whole"], 400); print(f"regions minus whole, plain scans: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"); print(f"{time.time() - t0:.0f} s")
