"""Stage 418, why does the scanner job's check fail? The saved reading of the 16 regions (stage 384, repaired reader) against this stage's reader, on the same saved products. Group numbers only, nothing ruled."""
import json
import sys
from pathlib import Path

import numpy as np

import bias304 as F
import cov418 as V
import read384 as Q
import repair384 as P

A = Path(sys.argv[1])
O = A / "stage384"
p, w = Q.people_of(O, "cov"), None
old = np.load(O / "cov2/cov_Rc_0_side.npy")
new = np.load(A / "stage418c/reads/fine_Rc0_side.npy")[:, :253]
d = np.abs(old - new)
say = lambda name, a, b: print(name, json.dumps({"R2 mean": [round(1 - float(a[0].mean()), 5), round(1 - float(b[0].mean()), 5)], "all people, largest": float(np.abs(a[0] - b[0]).max()), "measures over .001": int((np.abs(a[0] - b[0]) > 1e-3).sum()), "any draw, largest": float(np.abs(a - b).max()), "draws' means, largest": float(np.abs(a.mean(1) - b.mean(1)).max())}), flush=True)
print("shapes", old.shape, new.shape, "people", len(p.y), "new", int(p.held.sum()), "columns taken out", p.cov.shape[1])
say("saved against this stage's", old, new)
m = (p.y - p.y.mean(0)) / p.y.std(0)
k, wide = Q.joined(O, ["Rc0"], "side", "cov")
got, tie = {n: np.zeros(m.shape) for n in ("384", "418")}, []
seen = np.zeros(m.shape)
for f, (fit, out) in enumerate(p.folds):
    y = Q.without(p.cov, m, fit)
    g, size = k[f], np.diag(k[f])
    got["384"][out] = P.read(g[np.ix_(fit, fit)], g[np.ix_(out, fit)], size[fit], size[out], wide[f], y[fit], p.cov[fit], p.cov[out])
    r = V.Reader(g, wide[f], fit, out, p.cov)
    got["418"][out] = r.guess(y[fit], *r.choose(y[fit]))
    seen[out] = y[out]
    tie.append([float(np.abs(got["384"][out] - got["418"][out]).max())])
x = {n: F.unread(F.weights(int(p.held.sum()), p.seed), seen[p.held], g[p.held]) for n, g in got.items()}
print("largest difference of a prediction, by fold", tie)
say("384's program again against its saved file", x["384"], old)
say("this stage's reader again against its saved file", x["418"], new)
say("the two programs now", x["384"], x["418"])
worst = np.unravel_index(np.abs(old - new).argmax(), old.shape)
j = int(worst[1])
print("the worst measure: R2 saved", round(1 - float(old[0, j]), 4), "here", round(1 - float(new[0, j]), 4), "spread over folds of its penalties not shown")
print("DIAG DONE")
