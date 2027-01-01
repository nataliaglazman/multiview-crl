"""Before rule 3 of the loss-only check: can the way the extra was cut hide shared content? Made-up data. The contrastive codes are PERFECTLY aligned here (T1 and FLAIR hold the same 20 things, plus each run's own noise).
The rebuilding model's T1 code holds some of those things and its FLAIR code others. Cut 'separately': take out of each scan's code what the other model's code of that scan predicts (stage 291). Cut 'the same': take out of both what its two codes together predict."""
import os, warnings; warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from itertools import permutations
from sklearn.linear_model import RidgeCV
A = np.logspace(-2, 4, 7); fit = lambda x, y: RidgeCV(alphas=A, alpha_per_target=True).fit(x, y); R2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
def one(seed, both, t1only, flonly, n=1552, tr=1121, k=20, noise=.7):
    r = np.random.default_rng([309, seed]); c = r.standard_normal((n, k)); see = lambda s: s @ np.linalg.qr(r.standard_normal((s.shape[1], s.shape[1])))[0] + noise * r.standard_normal(s.shape)
    ae = {"T1": see(np.hstack((c[:, :both + t1only], r.standard_normal((n, 10))))), "FL": see(np.hstack((c[:, :both], c[:, both + t1only:both + t1only + flonly], r.standard_normal((n, 10)))))}; z = {(i, v): see(c) for i in range(3) for v in ae}; out = {}
    for way in ("separately", "the same"):
        e = {}
        for (i, v), y in z.items(): x = ae[v] if way == "separately" else np.hstack((ae["T1"], ae["FL"])); e[i, v] = y[tr:] - fit(x[:tr], y[:tr]).predict(x[tr:])
        def score(flip):
            s = []
            for i, j in permutations(range(3), 2):
                for v, w in (("T1", "FL"), ("FL", "T1")):
                    x, y = e[i, v], e[j, w if flip else v]; p = np.zeros_like(y); F = np.array_split(np.random.default_rng(290).permutation(len(y)), 5)
                    for h in F: f = np.setdiff1d(np.arange(len(y)), h); p[h] = fit(x[f], y[f]).predict(x[h])
                    s.append(R2(y, p))
            return np.mean(s)
        out[way] = score(False), score(True)
    return out
for name, a in (("the two rebuilding codes hold different halves", (0, 10, 10)), ("both hold the same 14, neither holds 6", (14, 0, 0)), ("8 in both, 5 only in T1's, 5 only in FLAIR's, 2 in neither", (8, 5, 5))):
    R = [one(s, *a) for s in range(6)]; print(name, "|", " | ".join(f"cut {w}: same scan {np.mean([r[w][0] for r in R]):.3f}, other scan {np.mean([r[w][1] for r in R]):.3f}" for w in ("separately", "the same")))
