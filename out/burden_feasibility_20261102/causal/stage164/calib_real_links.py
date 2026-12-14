"""Real case at stronger links, current SYN (15 sites), no shuffles: found, ratios, hits; 'does not explain' and rule N's
'neither' need no shuffles. 'explains' is approximated as r <= .5 with <= 1 hit (the shuffle condition only tightens it)."""
import sys
import numpy as np
import nfl_check as C
from joblib import Parallel, delayed

def one(yr, draw):
    syn = dict(C.SYN, y_real=yr)
    problem, arms, sets, y, rows = C.toy("real", draw, syn)
    rep, _, _ = C.evaluate(problem, arms, sets, y, rows, C.runner(1), shuffles=0)
    return yr, draw, rep["none"]["partial_r2"], rep["none"]["found"], {s: (e["ratio"], e["hits"]) for s, e in rep["sets"].items()}

links = [float(x) for x in sys.argv[1].split(",")]
out = Parallel(n_jobs=int(sys.argv[2]), backend="loky")(delayed(one)(l, d) for l in links for d in range(10))
for l in links:
    rs = [o for o in out if o[0] == l]
    dne = lambda o, s: o[4][s][0] >= C.HOLDS and o[4][s][1] >= C.NEED
    exp = lambda o, s: o[4][s][0] <= C.EXPLAINS and o[4][s][1] <= 1
    print(f"== real y_real {l}: found {sum(o[3] for o in rs)}/10; none partial R2 mean {np.mean([np.mean(o[2]) for o in rs]):.3f}")
    print(f"   every set 'does not explain' {sum(all(dne(o, s) for s in C.SETS) for o in rs)}/10; ALL 'does not explain' (N reads neither) {sum(dne(o, 'ALL') for o in rs)}/10; any set ~explains {sum(any(exp(o, s) for s in C.SETS) for o in rs)}/10")
    for s in C.SETS:
        print(f"   {s}: ratio {' '.join(f'{o[4][s][0]:.2f}' for o in rs)} | hits {[o[4][s][1] for o in rs]}")
    print(f"   none: {' '.join(f'{np.mean(o[2]):.3f}' for o in rs)}", flush=True)
