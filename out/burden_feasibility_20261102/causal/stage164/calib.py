"""Calibrate S164's toy without shuffles: does stage 159's pipeline find each planted link, and how far does each set
move it (ratios only; 'explains' needs the shuffles, so it is not read here)."""
import sys, json
import numpy as np
import nfl_check as C
from joblib import Parallel, delayed

VARIANTS = {
    "cell15": ("cell", {"sites": 15}),
    "age_exp_.5": ("age", {"code_age": .5, "y_age": .5}),
    "age_hinge_.5": ("age", {"code_age": .5, "y_age": .5, "age_shape": "hinge"}),
    "real_.20": ("real", {"y_real": .20}),
}

def one(name, draw):
    case, over = VARIANTS[name]
    syn = dict(C.SYN, **over)
    problem, arms, sets, y, rows = C.toy(case, draw, syn)
    rep, _, _ = C.evaluate(problem, arms, sets, y, rows, C.runner(1), shuffles=0)
    return name, draw, rep["none"]["partial_r2"], rep["none"]["found"], {s: (e["ratio"], e["hits"]) for s, e in rep["sets"].items()}

names = sys.argv[1].split(",")
out = Parallel(n_jobs=int(sys.argv[2]), backend="loky")(delayed(one)(n, d) for n in names for d in range(10))
for name in names:
    rs = [o for o in out if o[0] == name]
    print(f"== {name}: found {sum(o[3] for o in rs)}/10; none partial R2 mean {np.mean([np.mean(o[2]) for o in rs]):.3f}")
    for s in C.SETS:
        r = [o[4][s][0] for o in rs]; h = [o[4][s][1] for o in rs]
        print(f"   {s}: ratio {' '.join(f'{x:.2f}' for x in r)} | hits {h}")
