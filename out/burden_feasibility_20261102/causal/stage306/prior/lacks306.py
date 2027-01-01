"""Splits the bias a code leaves in two: what the code lacks (the bias that goes when the true factors are added at the code's own scale) and what the adjustment step cannot handle (what stays). Known codes only. No training."""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
import known306 as K; from known306 import S, U, B
T = range(30, 70); G = {"contrastive 10": range(66, 71), "contrastive 32": (76, 77), "simpler 128": (166, 167), "autoencoder 10": range(66, 71), "autoencoder 16": range(76, 81), "pc": (16, 32, 64, 128)}
def job(n, s, kind):
    _, z, _, adj, own, _ = U.load(S.REF); B.learner(kind); x = K.x_of(n, s, "both"); t = np.column_stack(((z - z.mean(0)) / z.std(0) * np.sqrt(np.mean(x.std(0) ** 2)), x)); r = [np.arange(len(z))]
    return (f"pc {s}" if n == "pc" else n), kind, B.errors(z, adj, own, x, T, r), B.errors(z, adj, own, t, T, r)
if __name__ == "__main__":
    t = time.time(); J = sorted([(n, s, k) for n, ss in G.items() for s in ss for k in ("tuned", "fixed")], key=lambda j: (j[2] == "fixed", -(j[1] if j[0] == "pc" else 0))); R = Parallel(n_jobs=int(sys.argv[1]))(delayed(job)(*j) for j in J); json.dump(R, open("lacks.json", "w")); rng = np.random.default_rng(305)
    g = lambda n, k: [np.array([r[i] for r in R if r[0] == n and r[1] == k]) for i in (2, 3)]; rm = lambda a: np.sqrt((a ** 2).mean(-1)).mean()
    for k in ("tuned", "fixed"):
        ref = np.subtract(*g("contrastive 10", k)); print(f"\n{k} penalties, both scans, 40 studies: bias left = what the code lacks + what stays with the true factors added | lacks: more than contrastive 10 [95%] | error of one study")
        for n in dict.fromkeys(r[0] for r in R):
            a, c = g(n, k); m = a - c; d = []
            for _ in range(4000): s = rng.integers(0, 40, 40); d.append(m[rng.integers(0, len(m), len(m))][:, s].mean() - ref[rng.integers(0, len(ref), len(ref))][:, s].mean())
            print(f"  {n:15s} {len(a)} codes  {a.mean():+.3f} = {m.mean():+.3f} {c.mean():+.3f} | {m.mean()-ref.mean():+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}] | {rm(a):.3f}")
    print(f"{time.time()-t:.0f} s")
