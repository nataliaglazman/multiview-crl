"""Can the final rules tell known cases apart? Rule 2 on 200 studies the stage will not use (task seeds 300-499), rule 3 on quick check U2's 40 studies of 250 people. Known codes only, no training."""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
import known306 as K; from known306 import S, U, B
G = {"contrastive 10": range(66, 76), "contrastive 32": range(76, 81), "simpler 128": range(166, 171), "autoencoder 16": range(76, 81), "pc": (32, 64)}
def job(n, s):
    _, z, _, adj, own, _ = U.load(S.REF); B.learner("fixed"); return f"pc {s}" if n == "pc" else n, B.errors(z, adj, own, K.x_of(n, s, "both"), range(300, 500), [np.arange(len(z))])
t = time.time(); R = Parallel(n_jobs=8)(delayed(job)(n, s) for n, ss in sorted(G.items(), key=lambda g: g[0] != "simpler 128") for s in ss); arr = lambda n: np.array([e for k, e in R if k == n]); rng = np.random.default_rng(306); c = arr("contrastive 10")
print("Rule 2, average bias, both scans, 200 studies (contrastive 10: %+.3f)" % c.mean())
for n in dict.fromkeys(k for k, _ in R): g = K.boot(arr(n), c, rng, 4000); print(f"  {n:15s} {len(arr(n)):2d} codes {arr(n).mean():+.3f}; gap {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] -> {'caught up' if g[2] < .025 else 'still behind' if g[0] >= .025 and g[1] > 0 else 'partly'}")
o = json.load(open(U.H / "u2_250.json")); L = json.load(open("last_small.json")); fam = {"contrastive 10": ("contrastive", 10), "contrastive 32": ("contrastive", 32), "simpler 128": ("second", 128)}; rm = lambda a: np.sqrt((a ** 2).mean(-1)).mean()
h = lambda n: np.array([o[f"{fam[n][0]}{fam[n][1]}_s{s} / tuned"] for s in U.SEEDS[fam[n]]]) if n in fam else np.array([e for q, e in L if q[0] == n and q[2] == "tuned"]); b = h("contrastive 10"); print("Rule 3, one study's error, 250 people, tuned penalties (contrastive 10: %.3f)" % rm(b))
for n in ("contrastive 32", "simpler 128", "autoencoder 10", "autoencoder 16", "pc 32", "pc 64", "pc 128"):
    a = h(n); q = []
    for _ in range(4000): s = rng.integers(0, 40, 40); q.append(rm(a[rng.integers(0, len(a), len(a))][:, s]) / rm(b[rng.integers(0, len(b), len(b))][:, s]))
    r = rm(a) / rm(b), *np.percentile(q, [2.5, 97.5]); print(f"  {n:15s} {rm(a):.3f}; ratio {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}] -> {'larger' if r[0] >= 1.25 and r[1] > 1 else 'as small' if r[0] < 1.10 and r[2] < 1.25 else 'not decided'}")
print(f"{time.time()-t:.0f} s")
