"""Stage 271, post hoc and described: does each parcel's own C block read the exclusion targets r_k (k ventricle,
burden; given S = brain, thickness, sulcal, the g09 pairs' S in seed 166)? If the other parcels read them too, a
code's read of r_k in a g09 pair is content both blocks hold, not a leak from g09."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import core271 as K
import run271 as R
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 166
tr, te, st = R.codes(seed)
res = K.Residualizer(K.factors("train"), K.factors("test"))
c = np.load(HERE / "run" / "residuals.npz")
res.cache = {tuple(int(x) for x in k.split("_") if x != ""): c[k] for k in c.files}
out = {}
for i, j in K.pairs():
    if "g09" not in (i, j):
        continue
    s, u = K.pair_truth(st[i], st[j])
    out[str(s)] = (s, u)
print({k: [K.NAMES[f] for f in v[1]] for k, v in out.items()})
report = {}
for key, (s, u) in out.items():
    if not u:
        continue
    tg = np.column_stack([res.r(k, s) for k in u])
    rows = {}
    for c_ in K.PARCELS:
        r2 = [K.kernel_r2_multi(te[c_][v], tg) for v in (0, 1)]
        rows[c_] = {K.NAMES[k]: [round(float(r2[0][n]), 3), round(float(r2[1][n]), 3)] for n, k in enumerate(u)}
        print(seed, [K.NAMES[f] for f in s], c_, rows[c_], flush=True)
    report[key] = {"S": [K.NAMES[f] for f in s], "U": [K.NAMES[f] for f in u], "reads_T1_FLAIR": rows}
(HERE / "posthoc" / f"input_r_reads_C{seed}.json").write_text(json.dumps(report, indent=1))
