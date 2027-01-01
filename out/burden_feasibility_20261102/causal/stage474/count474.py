"""Stage 474, looked at AFTER the results, described only: how many directions do T1 and FLAIR share? A count that turning directions up or
down cannot change: the pairs of directions are found on the training people, their correlations are taken in new people, and the squares are added."""
import json

import numpy as np

import align474 as M

out = {}
print("network: shared directions in new people (sum of squared correlations), copies | pairs with correlation above .8, .7, .5 in new people | the same sum in training people (inflated)")
for k in M.KINDS:
    r = [np.maximum(np.load(M.O / f"parts/{k}_{s}.npz")["pairs|new"], 0) for s in M.KINDS[k]]
    t = [np.maximum(np.load(M.O / f"parts/{k}_{s}.npz")["pairs|training"], 0) for s in M.KINDS[k]]
    n = [float((x**2).sum()) for x in r]
    out[k] = dict(shared=n, above={q: [int((x > q).sum()) for x in r] for q in (.8, .7, .5)}, training=[float((x**2).sum()) for x in t])
    print(f"  {k:13s} {np.mean(n):6.1f}  ({' '.join(f'{x:.1f}' for x in n)}) | " + ", ".join(f"{np.mean([(x > q).sum() for x in r]):.0f}" for q in (.8, .7, .5)) + f" | {np.mean(out[k]['training']):.0f}")
(M.HERE / "results/count.json").write_text(json.dumps(out, indent=1))
