"""Made-up numbers: score395.part against stage 384's own bias_part (ways323.fold_fits), and the time of a full code on one core."""
import os
import tempfile
import time
from pathlib import Path

import numpy as np

import all371 as X
import bias304 as F
import panel_check
import read384 as R
import score260
import score395 as S
import ways323 as M

O = Path(tempfile.mkdtemp()); (O / "local").mkdir()
rng, n = np.random.default_rng(0), 982
z = rng.standard_normal((n, 40)); y = z @ rng.standard_normal((40, 253)) + 3 * rng.standard_normal((n, 253)); held = np.arange(n) >= 710
np.savez(O / "local/people.npz", rows=np.arange(n), y=y, held=held, cov=z[:, :3], at=np.arange(900), seed=np.array(181))
p, grams = R.people_of(O, "all"), {}
for v in range(2):
    x = np.tanh(z @ rng.standard_normal((40, 512)) / 4) + .5 * rng.standard_normal((n, 512)); k = np.zeros((5, n, n))
    for f, (fit, _) in enumerate(p.folds):
        q = (x - x[fit].mean(0)) / x[fit].std(0); k[f] = q @ q.T
    grams[f"all_{v}"], grams[f"all_{v}_columns"] = k, np.full(5, 512.)
np.savez(O / "local/gram_Sf.npz", **grams)
use, t0 = np.array([0, 7, 100, 200, 252]), time.process_time()
mine = S.part(O, ["Sf"], use); print(f"mine: {time.process_time() - t0:.0f} s of core time for 5 measures")
m, w = (p.y - p.y.mean(0)) / p.y.std(0), F.weights(int(held.sum()), p.seed)
ks, wide = R.joined(O, ["Sf"], "side", "all"); drawn = [F.studies(m[:, j], X.NAMES[j], F.K) for j in use]; t, o = (np.hstack([d[i] for d in drawn]) for i in (0, 1)); left = [t.copy(), o.copy()]
for f, (fit, out) in enumerate(p.folds):
    kern = R.kernel_of(ks[f], wide[f], fit, out, score260.GRIDS["wide"]); panel_check.LooKernel = lambda *_a, **_k: kern
    _, fits = M.fold_fits(None, None, m[np.ix_(fit, use)], t[fit], o[fit])
    for i in (0, 1): left[i][out] -= fits[M.GENTLE][i]
want = F.left(w, left[0][held], left[1][held]).reshape(len(w), len(use), F.K).mean(2)
print("largest distance in the bias:", np.abs(want - mine["bias"]).max(), "| bias", mine["bias"][0].round(3), "nothing", mine["price"][0].round(3))
assert np.abs(want - mine["bias"]).max() < 1e-9
if "full" in os.sys.argv:
    t0 = time.process_time(); S.part(O, ["Sf"]); print(f"a full code: {(time.process_time() - t0) / 60:.1f} core minutes")
