"""How much does the simulation's headline (bias .06 against .14 at 10 units, both scans) depend on its ten simulated studies? The same codes and learner on 100 studies. No training."""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
import size306 as S; from size306 import U, B
G = [("contrastive", 10, s) for s in range(66, 76)] + [("autoencoder", 10, s) for s in range(66, 76)] + [("contrastive", 16, s) for s in range(76, 81)] + [("autoencoder", 16, s) for s in range(76, 81)]; T = range(100)
def job(c, h):
    _, z, _, adj, own, x = U.load(c); B.learner("fixed"); return [*c, h], B.errors(z, adj, own, x[h], T, [np.arange(len(z))])
if __name__ == "__main__":
    t = time.time(); R = Parallel(n_jobs=int(sys.argv[1]))(delayed(job)(c, h) for c in G for h in U.HOW); json.dump(R, open("headline.json", "w")); rng = np.random.default_rng(305)
    D = lambda m, w, h: np.array([e for k, e in R if k[:2] == [m, w] and k[3] == h])
    for w in (10, 16):
        for h in U.HOW:
            a, c = D("autoencoder", w, h), D("contrastive", w, h); d = []; q = []
            for _ in range(5000): s = rng.integers(0, 100, 100); i, j = rng.integers(0, len(a), len(a)), rng.integers(0, len(c), len(c)); u, v = a[i][:, s].mean(), c[j][:, s].mean(); d.append(u - v); q.append(v / u)
            print(f"{w} units {h:5s} autoencoder {a.mean():.3f}, contrastive {c.mean():.3f}; gap {a.mean()-c.mean():+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]; contrastive / autoencoder {c.mean()/a.mean():.2f} [{np.percentile(q,2.5):.2f}, {np.percentile(q,97.5):.2f}] | first ten studies: {a[:, :10].mean():.3f}, {c[:, :10].mean():.3f}; the ten blocks of ten studies, gap: {np.round((a.mean(0)-c.mean(0)).reshape(10,10).mean(1),3).tolist()}")
    print(f"{time.time()-t:.0f} s")
