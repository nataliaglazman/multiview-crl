import sys, time, json
import numpy as np
from hole import *
cfgs = {
 "a": {},
 "b": dict(cN=.35, cP=1.0),
 "c": dict(cN=.6, cP=1.6, dc=.2),
 "d": dict(cN=.6, cP=1.4, dc=.6, nN=.15, nP=.15),
 "e": dict(cN=.5, cP=1.2, dc=0.0, kc=200),
 "f": dict(cN=.5, cP=1.2, dc=.35, nN=.35, nP=.5),
}
def go(k):
    t = time.time()
    got, p, n0, n1 = world(1, cfg=cfgs[k])
    x = blocks(got, n0)
    out = {}
    for q in ("N", "NN", "P", "NP"):
        new = [v[n0 + n1:] for v in x[q]]
        out[q] = [round(adni(x[q], n0, n1), 3), round(agree(new, p), 3), *(round(v, 3) for v in read(new, p))]
    return k, out, round(time.time() - t)
if __name__ == "__main__":
    from joblib import Parallel, delayed
    print("known: ADNI agreement N .641 NN .644 P .378 NP .483 | new N .673 .377, NN .676 .381, P .504 .411, NP .585 .433")
    for k, o, t in Parallel(n_jobs=6)(delayed(go)(k) for k in cfgs):
        print(k, cfgs[k], t, "s"); print("   " + "  ".join(f"{q} {v}" for q, v in o.items()))
